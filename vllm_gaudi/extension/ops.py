###############################################################################
# Copyright (C) 2024-2025 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
from typing import Callable, Optional, Tuple, List, Union
import habana_frameworks.torch as htorch
import torch
import torch.nn.functional as F
import math
import habana_frameworks.torch.core as htcore
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.extension.utils import FP8Matmul, get_kv_fetch_extra_args
from vllm_gaudi.extension.scales import ConvertScaleToHwAligned
import vllm.model_executor.layers.quantization as vllm_quant
import habana_frameworks.torch.utils.experimental as htexp
import types
from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization import get_quantization_config as vllm_get_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

is_hpu_gaudi2 = htexp._get_device_type() == htexp.synDeviceType.synDeviceGaudi2
is_hpu_gaudi3 = htexp._get_device_type() == htexp.synDeviceType.synDeviceGaudi3

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
if is_hpu_gaudi2:
    FP8_MAX = torch.finfo(torch.float8_e4m3fnuz).max

import logging
import os

logger = logging.getLogger(__name__)

# MAX_EXPERTS_PER_SLICE is needed for 1.20, up to 64 experts per slice
try:
    MAX_EXPERTS_PER_SLICE = int(os.environ.get("MAX_EXPERTS_PER_SLICE", -1))
except ValueError:
    logger.warning("Invalid MAX_EXPERTS_PER_SLICE value, using default -1")
    MAX_EXPERTS_PER_SLICE = -1

# Map model activation-config strings to the activation names the HPU fused-MoE
# op's MoeActivationMode_t enum accepts. The Gaudi gelu TPC kernel already uses
# the tanh approximation (see tpc_kernels .../gelu_f16.c: UNROLLED_KERNEL(..,
# tanh_f16, ..)), so HF's "gelu_pytorch_tanh" / "gelu_tanh" map to the op's
# plain "gelu" (numerically the tanh-approx GELU Gemma expects). Without this the
# fused-MoE op rejects the unknown activation string and the kernel cannot launch
# (Gemma4 MoE). The exact-vs-tanh GELU difference is ~1e-3 and does not affect
# inference correctness.
_MOE_ACTIVATION_ALIASES = {
    "gelu_pytorch_tanh": "gelu",
    "gelu_tanh": "gelu",
    "gelu_new": "gelu",
    "quick_gelu": "gelu",
}


def _as_activation_str(activation):
    """Normalize activation to string for HPU custom op."""
    if isinstance(activation, MoEActivation):
        activation = activation.value
    if activation == "situ":
        from vllm_gaudi.ops.hpu_situ_moe import situ_fused_alias
        return situ_fused_alias() or activation
    return _MOE_ACTIVATION_ALIASES.get(activation, activation)


def get_inc_quant_method(layer):
    return layer


def grouped_max(block_max, batch_size, block_groups):
    group_max = torch.full([batch_size + 1, *block_max.shape[1:]],
                           -math.inf,
                           dtype=block_max.dtype,
                           device=block_max.device)
    group_max = group_max.index_reduce_(0, block_groups, block_max, 'amax')
    group_max = group_max.index_select(0, block_groups)
    return group_max


def b2b_impl(tensor, block_mapping, matmul_op):
    shape = tuple(tensor.shape)
    return matmul_op(block_mapping, tensor.view(shape[0], -1)).view(-1, *shape[1:])


def batch2block(tensor, block_mapping, matmul_op=torch.matmul):
    return b2b_impl(tensor, block_mapping, matmul_op)


def block2batch(tensor, block_mapping, matmul_op=torch.matmul):
    return b2b_impl(tensor, block_mapping.t(), matmul_op)


def matmul_shape(lhs, rhs):
    lhs_shape = list(lhs.shape)
    rhs_shape = list(rhs.shape)
    common_shape = [max(left, right) for left, right in zip(lhs_shape[:-2], rhs_shape[:-2])]
    result = common_shape + [lhs_shape[-2]] + [rhs_shape[-1]]
    return result


def pipelined_pa(attn, value, block_bias, block_groups, block_mapping, sink, batch_size, matmul_av_op,
                 batch2block_matmul_op, block2batch_matmul_op):
    # When fp32_softmax is enabled attn is left in fp32 after Q@K
    # We can return to native dtype after we renormalize and calculate the adjustments
    if block_bias is not None and attn.dtype != block_bias.dtype:
        block_bias = block_bias.to(dtype=attn.dtype)
    # TODO: w/a with 5D req as the block_softmax kernel does not support 4D attn tensor, which is used in e.g. Granite-3B
    if get_config().fused_block_softmax and get_config().fused_block_softmax_adjustment and attn.dim() == 5:
        attn, block_max, block_sums = torch.ops.hpu.block_softmax(attn, block_bias, block_groups)
        if attn.dtype == torch.float32:
            attn = attn.to(value.dtype)
    else:
        if block_bias is not None:
            attn.add_(block_bias)
        block_max = attn.amax(dim=-1, keepdim=True)
        if sink is not None:
            block_max = torch.maximum(block_max, sink)
        attn = attn.sub(block_max)
        attn = attn.exp()
        if attn.dtype == torch.float32:
            attn = attn.to(value.dtype)
        if sink is None:
            block_sums = attn.sum(dim=-1, keepdim=True)
        else:
            attn_shape = attn.shape
            block_sums = attn.view(-1, attn_shape[-1]).sum(dim=-1, keepdim=True)
            attn_shape = list(attn_shape)
            attn_shape[-1] = 1
            block_sums = block_sums.view(attn_shape)
            attn_sink = sink.sub(block_max)
            attn_sink = attn_sink.exp()
            if attn_sink.dtype == torch.float32:
                attn_sink = attn_sink.to(value.dtype)
            #TODO: Removing this .sum and using attn_sink directly
            #results in wrong output which does not make sense.
            #Looks like a Synapse issue, need to investigate further.
            block_sums_sink = attn_sink.sum(dim=-1, keepdim=True)
            block_sums = block_sums + block_sums_sink
    attn = matmul_av_op(attn, value)
    if get_config().fused_block_softmax_adjustment:
        out_shape = list(attn.shape[:3]) + [1] * (attn.dim() - 3)
        rescale = torch.ops.hpu.block_softmax_adjustment(block_max, block_sums.to(block_max.dtype), block_groups,
                                                         batch_size, out_shape).to(attn.dtype)
    else:
        adjustment_target_shape = block_max.shape
        block_max = block_max.squeeze((-1, -2))
        block_sums = block_sums.squeeze((-1, -2))
        # Calculate maximum of blocks that belong to the same sequences
        # and cast adjustments to native dtype
        group_max = grouped_max(block_max, batch_size, block_groups)
        block_adjustment = (block_max - group_max).exp()
        if block_adjustment.dtype == torch.float32:
            block_adjustment = block_adjustment.to(value.dtype)
        sum_adjusted = block_sums.mul(block_adjustment)

        # Sum block's sums that belongs to the same sequences.
        # With an FP8 KV cache the b2b ops are unit-scale FP8Matmul, which would cast these softmax
        # denominators to FP8. On Gaudi2 that corrupts batched decode, so keep this reduction in the native dtype.
        if isinstance(block2batch_matmul_op, FP8Matmul):
            block2batch_matmul_op = torch.matmul
        if isinstance(batch2block_matmul_op, FP8Matmul):
            batch2block_matmul_op = torch.matmul
        group_sum_adjusted = block2batch(sum_adjusted, block_mapping, block2batch_matmul_op)
        group_sum_adjusted = batch2block(group_sum_adjusted, block_mapping, batch2block_matmul_op)
        sum_adjusted = sum_adjusted.view(*adjustment_target_shape)
        group_sum_adjusted = group_sum_adjusted.view(*adjustment_target_shape)
        block_adjustment = block_adjustment.view(*adjustment_target_shape)

        # For stability in case some of the sums have been zeroed out during block aggretation
        group_sum_adjusted = torch.maximum(group_sum_adjusted, sum_adjusted)
        # Post processing for the attention scores
        rescale = block_adjustment.div(group_sum_adjusted)
    attn = attn.mul(rescale)
    return attn


def flat_pa_mla(query, key_cache, value_cache, block_list, block_mapping, block_bias, block_groups, block_size, scale,
                matmul_qk_op, matmul_av_op, batch2block_matmul_op, block2batch_matmul_op, keys_fetch_func,
                values_fetch_func, kv_lora_rank):
    batch_size = query.size(0)
    q_heads = query.size(1)
    kv_heads = key_cache.size(1)

    query = batch2block(scale * query, block_mapping, batch2block_matmul_op).unsqueeze(-2)
    key = keys_fetch_func(key_cache.unflatten(0, (-1, block_size)), block_list)
    if value_cache is not None:
        value = values_fetch_func(value_cache.unflatten(0, (-1, block_size)), block_list)
        key = torch.concat((value, key), dim=-1)
    elif kv_lora_rank is not None:
        value = key[..., :kv_lora_rank]
    else:
        assert False, "value_cache is None and kv_lora_rank is None"

    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    block_bias = block_bias.unsqueeze(1).unsqueeze(2)
    if kv_heads != q_heads:
        block_bias = block_bias.unsqueeze(1)
        query = query.unflatten(1, (kv_heads, -1))
        key = key.unflatten(1, (kv_heads, 1))
        value = value.unflatten(1, (kv_heads, 1))
        key = key.transpose(3, 4)
    else:
        key = key.transpose(2, 3)

    if get_config().fp32_softmax:
        attn = torch.empty(matmul_shape(query, key), dtype=torch.float32, device=query.device)
        attn = matmul_qk_op(query, key, out=attn)
    else:
        attn = matmul_qk_op(query, key)

    attn = pipelined_pa(attn,
                        value,
                        block_bias,
                        block_groups,
                        block_mapping,
                        None,
                        batch_size=batch_size,
                        matmul_av_op=matmul_av_op,
                        batch2block_matmul_op=batch2block_matmul_op,
                        block2batch_matmul_op=block2batch_matmul_op)
    attn = block2batch(attn, block_mapping, block2batch_matmul_op)
    attn = attn.squeeze(-2)
    if kv_heads != q_heads:
        attn = attn.flatten(1, 2)
    return attn


def flat_pa(query, key_cache, value_cache, block_list, block_mapping, block_bias, block_groups, block_size, scale,
            matmul_qk_op, position_bias, matmul_av_op, batch2block_matmul_op, block2batch_matmul_op, keys_fetch_func,
            values_fetch_func, sinks, k_scales, v_scales, **ignored_args):
    batch_size, _, hidden_size = query.shape
    _, kv_heads, head_size = key_cache.shape
    q_heads = hidden_size // head_size
    k_scales_uf = None
    v_scales_uf = None
    if k_scales is not None:
        k_scales_uf = k_scales.unflatten(0, (-1, block_size))
    if v_scales is not None:
        v_scales_uf = (v_scales[0].unflatten(0, (-1, block_size)), v_scales[1])

    query_shape = (-1, q_heads, 1, head_size)
    query = batch2block(scale * query, block_mapping, batch2block_matmul_op).view(query_shape)
    key = keys_fetch_func(key_cache.unflatten(0, (-1, block_size)),
                          **get_kv_fetch_extra_args(blocks=block_list, scales=k_scales_uf)).transpose(1, 2)
    value = values_fetch_func(value_cache.unflatten(0, (-1, block_size)),
                              **get_kv_fetch_extra_args(blocks=block_list, scales=v_scales_uf)).transpose(1, 2)
    block_bias = block_bias.unsqueeze(1).unsqueeze(2)
    sink = None
    if sinks is not None:
        sinks = sinks.reshape(sinks.shape[0], 1)
        sink = sinks.reshape(1, sinks.shape[0], 1, sinks.shape[1])
        sink = sink.expand(query.shape[0], -1, query.shape[-2], -1)
        # pipelined_pa adds exp(sink) to the partial sum of every block. Give each block
        # sink - log(n), with n the number of blocks of its sequence, so that the merged
        # sum holds exactly one exp(sink). Padding blocks map to no sequence and get n = 1.
        mapping = block_mapping.float()
        blocks_per_seq = torch.matmul(mapping, mapping.sum(0, keepdim=True).t()).clamp(min=1.0)
        sink = (sink.float() - torch.log(blocks_per_seq).view(-1, 1, 1, 1)).to(sinks.dtype)
        if kv_heads != q_heads:
            sink = sink.unflatten(1, (kv_heads, -1))
    if kv_heads != q_heads:
        query = query.unflatten(1, (kv_heads, -1))
        key = key.unflatten(1, (kv_heads, 1))
        value = value.unflatten(1, (kv_heads, 1))
        if position_bias is not None:
            position_bias = position_bias.unflatten(1, (kv_heads, -1))
        if block_bias is not None:
            block_bias = block_bias.unsqueeze(2)
    key = key.transpose(-2, -1)

    if get_config().fp32_softmax:
        attn = torch.empty(matmul_shape(query, key), dtype=torch.float32, device=query.device)
        if position_bias is not None:
            position_bias = position_bias.float()
        attn = matmul_qk_op(query, key, out=attn)
    else:
        attn = matmul_qk_op(query, key)

    if position_bias is not None:
        if attn.dtype != position_bias.dtype:
            attn = attn.to(dtype=position_bias.dtype)
        attn.add_(position_bias.unsqueeze(-2))

    attn = pipelined_pa(attn,
                        value,
                        block_bias,
                        block_groups,
                        block_mapping,
                        sink,
                        batch_size=batch_size,
                        matmul_av_op=matmul_av_op,
                        batch2block_matmul_op=batch2block_matmul_op,
                        block2batch_matmul_op=block2batch_matmul_op)
    attn = block2batch(attn, block_mapping, block2batch_matmul_op)
    attn = attn.squeeze(-2)

    if kv_heads != q_heads:
        attn = attn.flatten(1, 2)
    return attn


def _flex_prompt_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    **ignored_args,
) -> torch.Tensor:
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    def _causal(
        score: torch.Tensor,
        batch: torch.Tensor,
        head: torch.Tensor,
        token_q: torch.Tensor,
        token_kv: torch.Tensor,
    ) -> torch.Tensor:
        return torch.where(token_q >= token_kv, score, float("-inf"))

    from torch.nn.attention.flex_attention import flex_attention

    attn_weights = flex_attention(
        query,
        key,
        value,
        score_mod=_causal,
        enable_gqa=True,
        return_lse=False,
        block_mask=None,
        scale=scale,
    )

    attn_weights = attn_weights.transpose(1, 2)
    return attn_weights


def _naive_prompt_attention(query: torch.Tensor,
                            key: torch.Tensor,
                            value: torch.Tensor,
                            scale: float,
                            attn_bias: Optional[torch.Tensor] = None,
                            position_bias: Optional[torch.Tensor] = None,
                            matmul_qk_op=torch.matmul,
                            softmax_op=torch.softmax,
                            matmul_av_op=torch.matmul,
                            sinks: Optional[torch.Tensor] = None,
                            **ignored_args) -> torch.Tensor:
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    query_heads = query.size(1)
    kv_heads = key.size(1)
    if query_heads != kv_heads:
        query = query.unflatten(1, (kv_heads, -1))
        key = key.unflatten(1, (kv_heads, 1))
        value = value.unflatten(1, (kv_heads, 1))
        if position_bias is not None:
            position_bias = position_bias.unflatten(1, (kv_heads, -1))
        if attn_bias is not None:
            attn_bias = attn_bias.unsqueeze(2)
    attn_weights = matmul_qk_op(query * scale, key.transpose(-1, -2))
    if get_config().fp32_softmax:
        softmax_op = torch.softmax
        attn_weights = attn_weights.float()
        htcore.mark_step()
        if position_bias is not None:
            position_bias = position_bias.float()

    if position_bias is not None:
        if attn_weights.dtype != position_bias.dtype:
            attn_weights = attn_weights.to(dtype=position_bias.dtype)
            htcore.mark_step()
        attn_weights.add_(position_bias)
    if attn_bias is not None:
        if attn_weights.dtype != attn_bias.dtype:
            attn_bias = attn_bias.to(dtype=attn_weights.dtype)
        attn_weights.add_(attn_bias)
    if sinks is not None:
        sink = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        if query_heads != kv_heads:
            sink = sink.unflatten(1, (kv_heads, -1))
        combined_logits = torch.cat([attn_weights, sink], dim=-1)
        combined_logits = combined_logits - combined_logits.max(dim=-1, keepdim=True).values
        attn_weights = combined_logits
    if get_config().fp32_softmax:
        attn_weights = torch.softmax(attn_weights, dim=-1)
    else:
        attn_weights = softmax_op(attn_weights, dim=-1)
    if sinks is not None:
        attn_weights = attn_weights[..., :-1]
    attn_weights = attn_weights.to(query.dtype)
    attn_weights = matmul_av_op(attn_weights, value)

    if query_heads != kv_heads:
        attn_weights = attn_weights.flatten(1, 2)
    attn_weights = attn_weights.transpose(1, 2)
    return attn_weights


USING_INC = os.getenv("QUANT_CONFIG") is not None

# FusedSDPA indexes each q x kv plane of the attention bias with a 32-bit signed byte offset, so at
# 2**31 bytes the offset wraps and the forward silently returns NaN instead of raising. Measured on
# Gaudi3: a [1, 1, 8192, 130944] bf16 plane (2,145,386,496 B) is clean, [1, 1, 8192, 131072] (2**31 B)
# is not. The offset resets per plane, so batch size does not enter (a bs=2 tensor of 2.02 GiB whose
# planes are 1.01 GiB each runs clean).
_FSDPA_PLANE_MAX_BYTES = 2**31


def _fsdpa_num_q_tiles(attn_bias: Optional[torch.Tensor]) -> int:
    """Number of query tiles that keep each indexed q x kv plane under _FSDPA_PLANE_MAX_BYTES.

    Returns 1 (no tiling) when enable_fsdpa_q_tiling is off or the plane already fits, so shapes
    that are not at risk keep taking a byte-identical path through the kernel.

    The overflow is a signed-int32 byte offset the kernel forms while striding the bias plane, so
    the limit is byte-based on the bias's own element size and independent of the softmax precision
    (fp32 softmax upcasts internally but still strides the 2 B/elem bias -- confirmed no overflow at
    a 1.06 GiB bf16 plane under fp32 softmax).
    """
    if attn_bias is None or not get_config().enable_fsdpa_q_tiling:
        return 1
    plane_elem_bytes = attn_bias.element_size()
    # bias is [bs, 1, q_len, kv_len]; the kernel indexes one q_len x kv_len plane at a time.
    q_len = attn_bias.size(-2)
    kv_len = attn_bias.size(-1)
    plane_bytes = q_len * kv_len * plane_elem_bytes
    if plane_bytes < _FSDPA_PLANE_MAX_BYTES or q_len <= 1:
        return 1
    # tiling splits q_len, so the cost per query row is fixed.
    row_bytes = plane_bytes // q_len
    num_tiles = math.ceil(plane_bytes / _FSDPA_PLANE_MAX_BYTES)
    # Guard the rounding: ceil(q_len / num_tiles) can exceed the even split, so confirm the
    # resulting tile really fits and grow the count if it does not.
    while num_tiles < q_len and math.ceil(q_len / num_tiles) * row_bytes >= _FSDPA_PLANE_MAX_BYTES:
        num_tiles += 1

    # logger.warning(
    #     "Q-tiling FusedSDPA prompt attention: bias %s indexed plane is %d bytes (%dB/elem, "
    #     ">= %d, the 32-bit FusedSDPA limit); splitting the query dim into %d tiles.",
    #     tuple(attn_bias.shape), plane_bytes, plane_elem_bytes, _FSDPA_PLANE_MAX_BYTES, num_tiles)

    return num_tiles


def _fsdpa_prompt_attention(query: torch.Tensor,
                            key: torch.Tensor,
                            value: torch.Tensor,
                            scale: float,
                            fsdpa_op,
                            is_causal: bool,
                            attn_bias: Optional[torch.Tensor] = None,
                            valid_seq_lengths: Optional[torch.Tensor] = None,
                            window_size: Optional[int] = None,
                            sinks: Optional[torch.Tensor] = None,
                            **ignored_args) -> torch.Tensor:
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    padding_side = 'right'
    if get_config().fp32_softmax:
        softmax_mode = 'fp32'
    else:
        softmax_mode = 'fast'
    recompute_mode = True
    assert attn_bias is not None or valid_seq_lengths is not None, \
        'Either attn_bias or valid_seq_lengths must be != None'

    # moved to ModuleFusedSDPA and ModuleFP8FusedSDPA after the dispatching for sliced FusedSDPA when INC is not used
    if is_causal and attn_bias is not None and USING_INC:
        # TODO: causal + attn_bias is not yet supported
        is_causal = False
        valid_seq_lengths = None

    def call_fsdpa(q, bias):
        args = [
            q, key, value, bias, 0.0, is_causal, scale, softmax_mode, recompute_mode, valid_seq_lengths, padding_side
        ]
        if sinks is not None:
            args += [window_size] if window_size else [None]
        else:
            args += [window_size] if window_size else []
        # use sinks in fsdpa
        if sinks is not None:
            args += [sinks]
        return fsdpa_op(*args)

    # The kernel overflows a signed-int32 *byte* offset while striding the bias plane, so the limit
    # tracks the bias element size regardless of softmax precision (fp32 softmax upcasts internally
    # but still strides the 2 B/elem bias). No fp32 special-casing needed.
    num_q_tiles = _fsdpa_num_q_tiles(attn_bias)
    # Without a bias there is no plane to tile; _fsdpa_num_q_tiles already returns 1 for that case.
    if attn_bias is None or num_q_tiles == 1:
        attn_weights = call_fsdpa(query, attn_bias)
    else:
        # Attention rows are independent: a query tile attends to the full K/V, so its softmax is
        # already complete and the tiles simply concatenate. No online rescaling is needed, unlike
        # the KV chunking done by SlicedFusedSDPA. The explicit bias carries the causal structure,
        # so each tile only needs the matching rows of it.
        q_len = query.size(-2)
        tile = math.ceil(q_len / num_q_tiles)
        tiles = []
        for start in range(0, q_len, tile):
            end = min(start + tile, q_len)
            # Views, not copies: the bias slice is already contiguous (the trailing dim is whole),
            # and the untiled path likewise hands the kernel a transposed, non-contiguous query.
            tiles.append(call_fsdpa(query[..., start:end, :], attn_bias[..., start:end, :]))
        attn_weights = torch.cat(tiles, dim=-2)

    attn_weights = attn_weights.transpose(1, 2)
    if sinks is not None:
        htcore.mark_step()
    return attn_weights


def prompt_attention(
    impl: str,
    **args,
) -> torch.Tensor:
    _get_context(args)
    impl_mapping = {
        'naive_impl': _naive_prompt_attention,
        'fsdpa_impl': _fsdpa_prompt_attention,
        'flex_impl': _flex_prompt_attention,
    }
    assert impl in impl_mapping, f'Unsupported implementation: {impl}'
    return impl_mapping[impl](**args)


def _get_all(data, *keys):
    return [data.get(k, None) for k in keys]


def _include_past(tensor_str, fn_str, cache_str, scales_str, args):
    all_tensors = _get_all(args, tensor_str, fn_str, cache_str, scales_str, 'block_list', 'block_size')
    current, fn, cache, scales, block_list, block_size = all_tensors
    all_beside_scales = (current, fn, cache, block_list, block_size)
    if all(t is not None for t in all_beside_scales):
        is_v_scales = scales is not None and isinstance(scales, tuple)
        is_k_scales = scales is not None and not is_v_scales
        if is_v_scales:
            scales_uf = (scales[0].unflatten(0, (-1, block_size)), scales[1])
        elif is_k_scales:
            scales_uf = scales.unflatten(0, (-1, block_size))
        else:
            scales_uf = None
        past = fn(cache.unflatten(0, (-1, block_size)), **get_kv_fetch_extra_args(blocks=block_list, scales=scales_uf))
        past = past.reshape(current.size(0), -1, past.shape[2], past.shape[3])
        current = torch.concat((past, current), dim=1)
        args[tensor_str] = current


def _get_context(args):
    _include_past('key', 'keys_fetch_func', 'key_cache', 'k_scales', args)
    _include_past('value', 'values_fetch_func', 'value_cache', 'v_scales', args)


class LoraMask:
    lora_mask = None

    @staticmethod
    def setLoraMask(mask):
        LoraMask.lora_mask = mask

    @staticmethod
    def getLoraMask():
        return LoraMask.lora_mask


def dispatch_bgmv_linear(
    y: torch.Tensor,
    x: torch.Tensor,
    wa_t_all: torch.Tensor,
    wb_t_all: torch.Tensor,
    layer_idx: int,
    scale: float,
):
    """
    `wa_t_all` and `wb_t_all` contains all LoRA A and LoRA B weight matrices
    stacked at dimension 0 into single tensors, assuming same rank. `wa` is the
    reshaped and transposed version of `wa_t_all` of shape
    (h_in, max_loras * lora_rank) and `wb` is the transposed and reshaped
    version of `wb_t_all` of shape (max_loras * lora_rank, h_out).

    Matmul input `x` with `wa`. Multiply `x` with a mask to zero-out inputs of
    inactive LoRA indices. Matmul masked output with `wb` and scale it to get
    the final output.
    """

    assert layer_idx == 0, f'layer_idx should be 0, but got {layer_idx}'
    mask = LoraMask.getLoraMask()

    wa = wa_t_all[:, 0, :, :]
    wb = wb_t_all[:, 0, :, :].transpose(1, 2)
    wa = wa.reshape(wa.shape[0] * wa.shape[1], wa.shape[2]).transpose(0, 1)
    wb = wb.reshape(wb.shape[0] * wb.shape[1], wb.shape[2])

    out = x @ wa
    assert (out.shape == mask.shape)
    out = out * mask
    out = out @ wb
    y += out * scale


def dispatch_bgmv_embedding(
    y: torch.Tensor,
    x: torch.Tensor,
    wb_t_all: torch.Tensor,
    layer_idx: int,
):
    """
    `wb_t_all` contains all LoRA-B weight matrices stacked at dimension 0 into
    a single tensor, assuming same rank. `wb` is the transposed and reshaped
    version of `wb_t_all` of shape (num_loras * lora_rank, embedding_dim).

    Output of LoRA-A embedding (tensor x) is repeated max_loras times to match
    the shape of `wb`. Multiply `x` with a mask to zero-out inputs of inactive
    LoRA indices. Matmul masked output with `wb` and scale it to get the final
    output.
    """

    assert layer_idx == 0, f'layer_idx should be 0, but got {layer_idx}'
    max_loras = wb_t_all.size(0)

    x = x.repeat(1, max_loras)
    x = x * LoraMask.getLoraMask()
    wb = wb_t_all[:, 0, :, :].transpose(1, 2)
    wb = wb.reshape(wb.shape[0] * wb.shape[1], wb.shape[2])
    out = x @ wb
    y += out


class MoeMatmul(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def set_weight(self, w):
        self.weight = w

    def set_bias(self, b):
        self.bias = b

    def forward(self, state, expert_id, w):
        raise NotImplementedError()


class VllmMixtureOfExpertsOpBase(torch.nn.Module):

    def __init__(self,
                 global_num_experts: int,
                 num_total_experts: int,
                 experts_min: int = 0,
                 experts_max: int = 8,
                 bias=None,
                 dispatch_fn: Callable[[torch.Tensor], torch.Tensor] = None):
        super().__init__()
        self.experts_min = experts_min
        self.experts_max = experts_max
        self.global_num_experts = global_num_experts
        self.num_experts = num_total_experts
        self.bias = bias

        if MAX_EXPERTS_PER_SLICE > 0:
            max_expert_per_slice = MAX_EXPERTS_PER_SLICE
        else:
            max_expert_per_slice = self.num_experts
        self.moe_n_slice = 1 if self.num_experts <= max_expert_per_slice \
                else self.num_experts // max_expert_per_slice
        self.num_expert_per_group = self.num_experts // self.moe_n_slice
        """
        chunk_size is a key performance tuning parameter for the op
        torch.ops.hpu.mixture_of_experts operator, and its configuration
        depends on the number of tokens, so we set it by different values.
        """
        self.chunk_size_list = get_config().moe_chunk
        self.token_boundary_list = get_config().moe_token_boundary
        assert len(self.chunk_size_list) == len(
            self.token_boundary_list), (f"chunk_size_list({len(self.chunk_size_list)}) and "
                                        f"token_boundary_list({len(self.token_boundary_list)}) must be the same length")
        """
        dispatch_func is used to dispatch quantized tokens under data parallel
        acenario.
        """
        self.dispatch_func = dispatch_fn

    def _get_extra_kwargs(self, tokens_num: int):
        if self.chunk_size_list:
            chunk_size = self.chunk_size_list[-1]
            for idx, threshold in enumerate(self.token_boundary_list):
                if tokens_num <= threshold:
                    chunk_size = self.chunk_size_list[idx]
                    break
            kwargs = {
                "chunk_size": chunk_size,
                "total_experts": self.global_num_experts,
            }
        else:
            kwargs = {}
        return kwargs

    def _get_dispatch_func(self):
        fn = self.dispatch_func
        return fn


class VllmMixtureOfExpertsOp(VllmMixtureOfExpertsOpBase):

    def __init__(self,
                 global_num_experts: int,
                 num_total_experts: int,
                 experts_min: int = 0,
                 experts_max: int = 8,
                 bias=None,
                 dispatch_fn: Callable[[torch.Tensor], torch.Tensor] = None):
        super().__init__(global_num_experts, num_total_experts, experts_min, experts_max, bias, dispatch_fn)
        # init list for w13(gate+up) and w2(down)
        self.w13_list = torch.nn.ModuleList([MoeMatmul() for _ in range(num_total_experts)])
        self.w2_list = torch.nn.ModuleList([MoeMatmul() for _ in range(num_total_experts)])

        # per-expert views used by forward() (tuple of tensors)
        self._cached_w13_views = None
        self._cached_w2_views = None
        self._cached_w13_bias_views = None
        self._cached_w2_bias_views = None

    def _cache_weight_lists(self):
        """Build and cache weight/bias *views only* (no torch.stack / no extra allocation)."""
        experts_range = range(self.num_experts)

        self._cached_w13_views = tuple(self.w13_list[i].weight.squeeze() for i in experts_range)
        self._cached_w2_views = tuple(self.w2_list[i].weight.squeeze() for i in experts_range)

        # optional bias views (no copy)
        if self.bias is not None:
            self._cached_w13_bias_views = tuple(self.w13_list[i].bias.squeeze() for i in experts_range)
            self._cached_w2_bias_views = tuple(self.w2_list[i].bias.squeeze() for i in experts_range)
        else:
            self._cached_w13_bias_views = None
            self._cached_w2_bias_views = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)
        # always rebuild packed cache after load.
        self._cache_weight_lists()

    def _apply(self, fn):
        # called by .to(device/dtype), etc. Always rebuild packed cache.
        ret = super()._apply(fn)
        self._cache_weight_lists()
        return ret

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu"):
        tokens_num, _ = hidden_states.shape
        activation = _as_activation_str(activation)
        kwargs = self._get_extra_kwargs(tokens_num) if self.bias is None else None

        # if cache wasn't built by the caller (e.g., after set_weight), build once here.
        if self._cached_w13_views is None or self._cached_w2_views is None:
            self._cache_weight_lists()

        w13_list = self._cached_w13_views
        w2_list = self._cached_w2_views

        if self.moe_n_slice == 1:
            if self.bias is not None:
                return torch.ops.hpu.mixture_of_experts.bias_fused_weights(hidden_states=hidden_states,
                                                                           expert_routing_table=expert_routing_table,
                                                                           router_weights=router_weights,
                                                                           w12=w13_list,
                                                                           w3=w2_list,
                                                                           w12_bias=self._cached_w13_bias_views,
                                                                           w3_bias=self._cached_w2_bias_views,
                                                                           permuted_weights=permuted_weights,
                                                                           experts_min=self.experts_min,
                                                                           experts_max=self.experts_max)
            else:
                return torch.ops.hpu.mixture_of_experts(hidden_states=hidden_states,
                                                        expert_routing_table=expert_routing_table,
                                                        router_weights=router_weights,
                                                        w12=w13_list,
                                                        w3=w2_list,
                                                        permuted_weights=permuted_weights,
                                                        activation=activation,
                                                        experts_min=self.experts_min,
                                                        experts_max=self.experts_max,
                                                        **kwargs)

        if self.bias is not None:
            w13_bias_list = self._cached_w13_bias_views
            w2_bias_list = self._cached_w2_bias_views

        for i in range(self.moe_n_slice):
            if self.bias is not None:
                start = i * self.num_expert_per_group
                end = (i + 1) * self.num_expert_per_group
                w13_bias_list_slice = w13_bias_list[start:end]
                w2_bias_list_slice = w2_bias_list[start:end]

                slice_final_hidden_states = torch.ops.hpu.mixture_of_experts.bias_fused_weights(
                    hidden_states=hidden_states,
                    expert_routing_table=expert_routing_table,
                    router_weights=router_weights,
                    w12=w13_list,
                    w3=w2_list,
                    w12_bias=w13_bias_list_slice,
                    w3_bias=w2_bias_list_slice,
                    permuted_weights=permuted_weights,
                    experts_min=self.experts_min,
                    experts_max=self.experts_max)
            else:
                start = i * self.num_expert_per_group
                end = (i + 1) * self.num_expert_per_group
                w13_list_slice = w13_list[start:end]
                w2_list_slice = w2_list[start:end]
                min_expert = self.experts_min + start
                max_expert = min_expert + self.num_expert_per_group - 1

                slice_final_hidden_states = torch.ops.hpu.mixture_of_experts(hidden_states=hidden_states,
                                                                             expert_routing_table=expert_routing_table,
                                                                             router_weights=router_weights,
                                                                             w12=w13_list_slice,
                                                                             w3=w2_list_slice,
                                                                             permuted_weights=permuted_weights,
                                                                             activation=activation,
                                                                             experts_min=min_expert,
                                                                             experts_max=max_expert,
                                                                             **kwargs)
            if i == 0:
                final_hidden_states = slice_final_hidden_states
            else:
                final_hidden_states += slice_final_hidden_states
            htorch.core.mark_step()
        return final_hidden_states


class DynamicFusedMOE(torch.nn.Module):

    def __init__(self, global_num_experts, num_total_experts):
        super().__init__()
        self.MoeOp = VllmMixtureOfExpertsOp(global_num_experts, num_total_experts)

    def forward(self, hidden_states, score, topk):
        htorch.core.mark_step()
        routing_weights = F.softmax(score, dim=1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, topk, dim=-1)
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        final_hidden_states = self.MoeOp(
            hidden_states=hidden_states,
            expert_routing_table=selected_experts,
            router_weights=routing_weights,
            permuted_weights=True,
            activation="silu",
        )

        return final_hidden_states.view(-1, hidden_states.shape[1])


def pad_weight(weight, block_size):
    """Pads a matrix to make its dimensions multiples of block_size."""
    M, N = weight.shape[-2:]
    block_size_m, block_size_n = block_size
    pad_M = (block_size_m - M % block_size_m) % block_size_m
    pad_N = (block_size_n - N % block_size_n) % block_size_n

    if pad_M == 0 and pad_N == 0:
        return weight, M, N  # No padding needed
    padded_weight = torch.nn.functional.pad(weight, (0, pad_N, 0, pad_M), mode='constant', value=0)
    return padded_weight, M, N  # Return original dimensions for unpadding


def unpad_weight(weight, original_M, original_N, keep_first_dim=False):
    """Removes padding from the matrix to restore its original shape."""
    if (weight.shape[-2] == original_M) and (weight.shape[-1] == original_N):
        return weight
    if keep_first_dim:
        return weight[:, :original_M, :original_N]
    else:
        return weight[:original_M, :original_N]


def pad_block_fp8_weight_naive(weight, weight_scale, block_size):

    assert len(block_size) == 2

    block_size_m, block_size_n = block_size
    weight_scale_m, weight_scale_n = weight_scale.shape[-2:]

    weight, orig_M, orig_N = pad_weight(weight, block_size)
    M, N = weight.shape[-2:]

    assert weight_scale_m == M // block_size_m
    assert weight_scale_n == N // block_size_n

    return weight, orig_M, orig_N


def dequant_block_fp8_weight_naive(weight,
                                   weight_scale,
                                   block_size,
                                   dtype=torch.bfloat16,
                                   original_M=None,
                                   original_N=None,
                                   do_unpad=False):
    if weight_scale is None:
        return weight
    if weight_scale.device != weight.device:
        weight_scale = weight_scale.to(weight.device)
    assert len(block_size) == 2

    weight_shape_len = len(weight.shape)

    block_size_m, block_size_n = block_size

    # mul scale
    if weight_shape_len == 2:
        weight_scale_m, weight_scale_n = weight_scale.shape
        weight_scale = weight_scale.view(weight_scale_m, 1, weight_scale_n, 1)
        weight = weight.view(weight_scale_m, block_size_m, weight_scale_n, block_size_n)
        dequant_weight = weight.to(dtype) * weight_scale.to(dtype)
        dequant_weight = dequant_weight.view(weight_scale_m * block_size_m, weight_scale_n * block_size_n)
        keep_first_dim = False
    elif weight_shape_len == 3:
        fd, weight_scale_m, weight_scale_n = weight_scale.shape
        weight_scale = weight_scale.view(fd, weight_scale_m, 1, weight_scale_n, 1)
        weight = weight.view(fd, weight_scale_m, block_size_m, weight_scale_n, block_size_n)
        dequant_weight = weight.to(dtype) * weight_scale.to(dtype)
        dequant_weight = dequant_weight.view(fd, weight_scale_m * block_size_m, weight_scale_n * block_size_n)
        keep_first_dim = True
    else:
        raise ValueError("Only support original weight shape is either 2 or 3")

    if do_unpad:
        dequant_weight = unpad_weight(dequant_weight, original_M, original_N, keep_first_dim=keep_first_dim)

    return dequant_weight


def apply_block_fp8_linear_hpu(
    input: torch.Tensor,
    layer: torch.nn.Module,
    block_size: List[int],
    bias: Optional[torch.Tensor] = None,
    do_unpad: bool = False,
    force_channel_fp8: bool = False,
) -> torch.Tensor:
    if force_channel_fp8:
        input_2d = input.view(-1, input.shape[-1])
        output = apply_fp8_linear_hpu(
            input_2d,
            layer.weight,
            layer.weight_scale_inv,
            bias,
        )
        return output.to(dtype=input.dtype).view(*input.shape[:-1], -1)
    return apply_block_fp8_linear_hpu_dequant(
        input,
        layer.weight,
        block_size,
        layer.weight_scale_inv,
        bias=bias,
        original_M=layer.orig_M,
        original_N=layer.orig_N,
        do_unpad=do_unpad,
    )


def apply_block_fp8_linear_hpu_dequant(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    original_M: Optional[torch.Tensor] = None,
    original_N: Optional[torch.Tensor] = None,
    do_unpad: bool = False,
) -> torch.Tensor:
    assert input_scale is None
    # View input as 2D matrix for fp8 methods
    input_2d = input.view(-1, input.shape[-1])
    original_M = original_M.data.item()
    original_N = original_N.data.item()
    weight = dequant_block_fp8_weight_naive(weight, weight_scale, block_size, input.dtype, original_M, original_N,
                                            do_unpad)
    output = torch.nn.functional.linear(input_2d, weight, bias=None)
    if bias is not None:
        output = output + bias
    return output.to(dtype=input.dtype).view(*input.shape[:-1], -1)


def apply_fp8_linear_hpu(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    trans_B: bool = True,
):
    if input_scale is None:
        x_fp8, x_scale = dynamic_quant(input)
    else:
        x_fp8 = torch.ops.hpu.cast_to_fp8_v2(input, 1.0 / input_scale, False, False, torch.float8_e4m3fn)[0]
        x_scale = input_scale
    output = torch.ops.hpu.fp8_gemm_v2(A=x_fp8,
                                       trans_A=False,
                                       B=weight,
                                       trans_B=trans_B,
                                       D=None,
                                       out_dtype=input.dtype,
                                       A_scale_inv=x_scale,
                                       B_scale_inv=weight_scale,
                                       bias=bias,
                                       accumulate=False)
    return output


def dynamic_quant(data, single_scale=False):
    if single_scale:
        scale = ((torch.abs(data)).max() + 1e-8) / FP8_MAX
    else:
        scale = ((torch.abs(data)).max(dim=-1).values + 1e-8) / FP8_MAX
        scale = scale.unsqueeze(-1)
    data_fp8 = torch.ops.hpu.cast_to_fp8_v2(data, 1.0 / scale, False, False, torch.float8_e4m3fn)[0]
    return data_fp8, scale.float()


# Note (Yi Liu): Necessary base func for INC to get dequantied weight
def get_dequant_weights_func(self, ) -> Optional[Callable[[torch.nn.Module], torch.Tensor]]:
    if self.quant_method is not None:
        quant_method = self.quant_method
        if hasattr(quant_method, "dequant_fp8_weight"):
            return quant_method.dequant_fp8_weight
    return None


def gaudi_weight_wrapper(weight_loader):
    """Wrapper for Gaudi weight conversion."""

    def wrapper(*args, **kwargs):
        if get_config().scale_adjustment:
            # loaded_weight may be passed positionally (args[1]) or as a
            # keyword. Upstream FusedMoE (vllm#47197) now calls
            # param.weight_loader(param=..., loaded_weight=..., ...) with
            # keyword-only args, so probe both.
            # weights will be always in fp8, but scales will be in fp32,
            # so we can detect it by dtype
            in_kwargs = "loaded_weight" in kwargs
            if in_kwargs:
                loaded_weight = kwargs["loaded_weight"]
            else:
                loaded_weight = args[1]
            if loaded_weight.dtype == torch.float8_e4m3fn:
                loaded_weight = (loaded_weight.float() * 0.5).to(torch.float8_e4m3fn)
            else:
                loaded_weight = (loaded_weight.data * 2.0)
            if in_kwargs:
                kwargs["loaded_weight"] = loaded_weight
            else:
                args = (args[0], loaded_weight) + args[2:]

        return weight_loader(*args, **kwargs)

    return wrapper


def synced_weight_loader(weight_loader):
    """Wrapper for Gaudi weight conversion."""

    def wrapper(*args, **kwargs):
        weight_loader(*args, **kwargs)
        torch.hpu.synchronize()

    return wrapper


def fp8_perchannel_linear_postprocess_weights(layer):
    # For INC path, we attach the dequant func to the layer
    inc_config = os.getenv("QUANT_CONFIG", None)
    if inc_config:
        layer.get_dequant_weights_func = types.MethodType(get_dequant_weights_func, layer)
    return layer


def fp8_block_linear_postprocess_weights(layer, force_channel_fp8=False):
    weight, orig_M, orig_N = pad_block_fp8_weight_naive(layer.weight.data, layer.weight_scale_inv.data,
                                                        layer.quant_config.weight_block_size)
    if force_channel_fp8:
        # convert to channel-wise fp8
        weight, weight_scale_inv = dynamic_quant(
            dequant_block_fp8_weight_naive(weight,
                                           layer.weight_scale_inv.data,
                                           layer.quant_config.weight_block_size,
                                           original_M=orig_M,
                                           original_N=orig_N,
                                           do_unpad=True))
        weight_scale_inv = weight_scale_inv.squeeze(-1)
        layer.weight.data.copy_(weight)
        layer.weight_scale_inv = torch.nn.Parameter(weight_scale_inv, requires_grad=False)
        # Scale is now per-channel, not per-block; clear stale block size to
        # prevent downstream code (e.g. scaled_dequantize) from using it as
        # a group_shape that is incompatible with the 1D channel-wise scale.
        layer.weight_block_size = None
        htorch.core.mark_step()
        return layer
    else:
        # For INC path, we attach the dequant func to the layer
        layer.get_dequant_weights_func = types.MethodType(get_dequant_weights_func, layer)

    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    orig_M = torch.nn.Parameter(torch.tensor(orig_M, dtype=torch.int32, device=weight.device), requires_grad=False)
    orig_N = torch.nn.Parameter(torch.tensor(orig_N, dtype=torch.int32, device=weight.device), requires_grad=False)
    layer.register_parameter("orig_M", orig_M)
    layer.register_parameter("orig_N", orig_N)
    htorch.core.mark_step()
    return layer


def fp8_block_moe_prepare_weights(layer, force_channel_fp8=False):
    if force_channel_fp8:
        # convert to channel-wise fp8
        w13_weight, w13_weight_scale_inv = dynamic_quant(
            dequant_block_fp8_weight_naive(layer.w13_weight.data, layer.w13_weight_scale_inv.data,
                                           layer.quant_config.weight_block_size))
        w2_weight, w2_weight_scale_inv = dynamic_quant(
            dequant_block_fp8_weight_naive(layer.w2_weight.data, layer.w2_weight_scale_inv.data,
                                           layer.quant_config.weight_block_size))
        w13_weight_scale_inv, w2_weight_scale_inv \
            = w13_weight_scale_inv.squeeze(-1), w2_weight_scale_inv.squeeze(-1)
        layer.w13_weight.data.copy_(w13_weight)
        layer.w2_weight.data.copy_(w2_weight)
        layer.w13_weight_scale_inv = torch.nn.Parameter(w13_weight_scale_inv, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(w2_weight_scale_inv, requires_grad=False)
        return fp8_channel_moe_prepare_weights(layer)

    for index in range(layer.moe_op.num_experts):
        layer.moe_op.w13_list[index].set_weight(layer.w13_weight[index])
        layer.moe_op.w13_list[index].set_scale_inv_fp8(layer.w13_weight_scale_inv[index])
        layer.moe_op.w13_list[index].set_weight_block_size(layer.quant_config.weight_block_size)

        layer.moe_op.w2_list[index].set_weight(layer.w2_weight[index])
        layer.moe_op.w2_list[index].set_scale_inv_fp8(layer.w2_weight_scale_inv[index])
        layer.moe_op.w2_list[index].set_weight_block_size(layer.quant_config.weight_block_size)
    htorch.core.mark_step()
    return layer


def fp8_channel_moe_prepare_weights(layer):
    for index in range(layer.moe_op.num_experts):
        layer.moe_op.w13_list[index].set_weight(layer.w13_weight[index])
        if hasattr(layer, "w13_weight_scale_inv"):
            layer.moe_op.w13_list[index].set_scale_inv_fp8(layer.w13_weight_scale_inv[index])
        elif hasattr(layer, "w13_weight_scale"):
            weight_scale_inv = layer.w13_weight_scale[index]
            layer.moe_op.w13_list[index].set_scale_inv_fp8(weight_scale_inv)
        else:
            weight_scale_inv = torch.ones(layer.w13_weight[index].shape[:-1],
                                          dtype=torch.bfloat16,
                                          device=layer.w13_weight[index].device)
            layer.moe_op.w13_list[index].set_scale_inv_fp8(weight_scale_inv)

        layer.moe_op.w2_list[index].set_weight(layer.w2_weight[index])
        if hasattr(layer, "w2_weight_scale_inv"):
            layer.moe_op.w2_list[index].set_scale_inv_fp8(layer.w2_weight_scale_inv[index])
        elif hasattr(layer, "w2_weight_scale"):
            weight_scale_inv = layer.w2_weight_scale[index]
            layer.moe_op.w2_list[index].set_scale_inv_fp8(weight_scale_inv)
        else:
            weight_scale_inv = torch.ones(layer.w2_weight[index].shape[:-1],
                                          dtype=torch.bfloat16,
                                          device=layer.w2_weight[index].device)
            layer.moe_op.w2_list[index].set_scale_inv_fp8(weight_scale_inv)

        if len(layer.moe_op.w2_list[index].scale_inv_fp8.shape) == 0 and len(
                layer.moe_op.w13_list[index].scale_inv_fp8.shape) == 1:
            layer.moe_op.w2_list[index].set_scale_inv_fp8(layer.moe_op.w2_list[index].scale_inv_fp8.repeat(
                layer.w2_weight.shape[1]).flatten().clone())
            '''
                When weight scale is per tensor quantized, w1 and w3 are combined so the shape of their weight scales become [2],
                but MoE requires [2 * out_channels], so it has to be reshaped as [2, 1],
                and repeated to [2, out_channels] and then flattened to [2 * out_channels].
                '''
            layer.moe_op.w13_list[index].set_scale_inv_fp8(layer.moe_op.w13_list[index].scale_inv_fp8.reshape(
                2, 1).repeat(1, layer.w13_weight.shape[1] // 2).flatten().clone())

    if hasattr(layer, "w13_input_scale"):
        layer.moe_op.w13_input_scale = layer.w13_input_scale
    if hasattr(layer, "w2_input_scale"):
        layer.moe_op.w2_input_scale = layer.w2_input_scale

    htorch.core.mark_step()
    return layer


class MoeFP8Matmul(torch.nn.Module):

    def __init__(
        self,
        block_size: Tuple[int, int] = (128, 128),
        high_precision=torch.bfloat16,
        quant_method=FusedMoeWeightScaleSupported.CHANNEL.value,
    ):
        super().__init__()
        self.block_size = block_size
        self.high_precision = high_precision
        self.is_dequantized = False
        self.quant_method = quant_method

    def set_weight(self, w: torch.Tensor):
        self.weight = w

    def set_scale_inv_fp8(self, scale_inv_fp8: torch.Tensor):
        self.scale_inv_fp8 = scale_inv_fp8

    def set_high_precision(self, high_precision=torch.bfloat16):
        self.high_precision = high_precision

    def set_weight_block_size(self, block_size: Tuple[int, int] = (128, 128)):
        self.block_size = block_size

    def get_dequant_weight(self):
        if self.quant_method == FusedMoeWeightScaleSupported.BLOCK.value:
            return dequant_block_fp8_weight_naive(
                self.weight,
                self.scale_inv_fp8,
                block_size=self.block_size,
                dtype=self.high_precision,
            )
        elif self.quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
            scale_dtype = self.scale_inv_fp8.dtype
            scale_inv_fp8 = self.scale_inv_fp8.to(self.weight.device)
            return (self.weight.to(scale_dtype) * scale_inv_fp8).to(self.high_precision)
        else:
            raise NotImplementedError(f"Dequantize weights for {self.quant_method} strategy is not supported. \
                Currently support block-wise and channel-wise strategy.")

    def forward(self, state, expert_id, w):
        raise NotImplementedError()

    def dequant_block_fp8_weight(self, layer: "MoeFP8Matmul") -> torch.Tensor:
        # This function is called by INC during either the measurement or quantization phase.
        # - In the quantization phase, INC requantizes the BF16 weight to FP8 and updates the weight.
        # - In the measurement phase, INC only measures the BF16 weight without updating it.
        # Tracking the BF16 weight can lead to Out of Memory (OoM) issues, so we avoid storing it.
        # If the weight has already been updated, we return it directly.
        if hasattr(layer, "updated_fp8_weight") and layer.updated_fp8_weight:
            return layer.weight

        dequant_weight = layer.get_dequant_weight()
        layer.is_dequantized = True
        return dequant_weight

    def get_dequant_weights_func(self, ) -> Optional[Callable[[torch.nn.Module], torch.Tensor]]:
        return self.dequant_block_fp8_weight


class VllmMixtureOfExpertsOpFP8(VllmMixtureOfExpertsOpBase):

    def __init__(self,
                 global_num_experts: int,
                 num_experts: int,
                 experts_min: int = 0,
                 experts_max: int = 8,
                 dispatch_fn: Callable[[torch.Tensor], torch.Tensor] = None):
        super().__init__(global_num_experts, num_experts, experts_min, experts_max, dispatch_fn)
        self.w13_list = torch.nn.ModuleList(
            [MoeFP8Matmul(quant_method=FusedMoeWeightScaleSupported.BLOCK.value) for _ in range(num_experts)])
        self.w2_list = torch.nn.ModuleList(
            [MoeFP8Matmul(quant_method=FusedMoeWeightScaleSupported.BLOCK.value) for _ in range(num_experts)])

    def forward(
        self,
        x,
        topk_ids,
        topk_weights,
        permuted_weights=True,
        activation="silu",
    ):
        tokens_num, _ = x.shape
        activation = _as_activation_str(activation)
        kwargs = self._get_extra_kwargs(tokens_num)
        w13_list = []
        w2_list = []
        for j in range(self.num_experts):
            w13_list.append(self.w13_list[j].get_dequant_weight())
            w2_list.append(self.w2_list[j].get_dequant_weight())
        htorch.core.mark_step()

        if self.moe_n_slice == 1:
            return torch.ops.hpu.mixture_of_experts(hidden_states=x,
                                                    expert_routing_table=topk_ids,
                                                    router_weights=topk_weights,
                                                    w12=w13_list,
                                                    w3=w2_list,
                                                    permuted_weights=permuted_weights,
                                                    activation=activation,
                                                    experts_min=self.experts_min,
                                                    experts_max=self.experts_max,
                                                    **kwargs)
        for i in range(self.moe_n_slice):
            w13_list_slice = w13_list[i * self.num_expert_per_group:(i + 1) * self.num_expert_per_group]
            w2_list_slice = w2_list[i * self.num_expert_per_group:(i + 1) * self.num_expert_per_group]
            min_expert = self.experts_min + i * self.num_expert_per_group
            max_expert = min_expert + self.num_expert_per_group - 1
            slice_final_hidden_states = torch.ops.hpu.mixture_of_experts(hidden_states=x,
                                                                         expert_routing_table=topk_ids,
                                                                         router_weights=topk_weights,
                                                                         w12=w13_list_slice,
                                                                         w3=w2_list_slice,
                                                                         permuted_weights=permuted_weights,
                                                                         activation=activation,
                                                                         experts_min=min_expert,
                                                                         experts_max=max_expert,
                                                                         **kwargs)
            htorch.core.mark_step()
            if i == 0:
                final_hidden_states = slice_final_hidden_states
            else:
                final_hidden_states += slice_final_hidden_states
        return final_hidden_states


class VllmMixtureOfExpertsOpFP8PerChannel(VllmMixtureOfExpertsOpBase):

    def __init__(self,
                 global_num_experts: int,
                 num_experts: int,
                 experts_min: int = 0,
                 experts_max: int = 8,
                 dispatch_fn: Callable[[torch.Tensor], torch.Tensor] = None):
        super().__init__(global_num_experts, num_experts, experts_min, experts_max, dispatch_fn)
        self.w13_list = torch.nn.ModuleList([MoeFP8Matmul() for _ in range(num_experts)])
        self.w2_list = torch.nn.ModuleList([MoeFP8Matmul() for _ in range(num_experts)])
        self.w13_input_scale = None
        self.w2_input_scale = None
        # Gated experts (act(gate) * up over a 2*I w13) are the default. Non-gated
        # experts (y = w2(act(w1 x)) over a single I-wide w13, e.g. Nemotron-H's
        # squared-ReLU) set this False so forward() tells the fused kernel to skip
        # its gate split+multiply. Set from layer.moe_config.is_act_and_mul at
        # build time in process_weights_after_loading.
        self.is_gated = True

        # cached views to avoid rebuilding lists every forward
        self._cached_w13_views = None
        self._cached_w2_views = None
        self._cached_w13_scale_views = None
        self._cached_w2_scale_views = None

    def _cache_weight_lists(self):
        experts_range = range(self.num_experts)
        self._cached_w13_views = tuple(self.w13_list[i].weight.squeeze() for i in experts_range)
        self._cached_w2_views = tuple(self.w2_list[i].weight.squeeze() for i in experts_range)
        self._cached_w13_scale_views = tuple(self.w13_list[i].scale_inv_fp8.squeeze() for i in experts_range)
        self._cached_w2_scale_views = tuple(self.w2_list[i].scale_inv_fp8.squeeze() for i in experts_range)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)
        self._cache_weight_lists()

    def _apply(self, fn):
        ret = super()._apply(fn)
        self._cache_weight_lists()
        return ret

    def forward(
        self,
        x,
        topk_ids,
        topk_weights,
        permuted_weights=True,
        activation="silu",
    ):
        tokens_num, _ = x.shape
        activation = _as_activation_str(activation)
        kwargs = self._get_extra_kwargs(tokens_num)
        # Non-gated experts tell the fused kernel to skip the gate split+multiply.
        # Added only when non-gated so gated layers pass the exact kwargs they did
        # before and stay compatible with Habana runtimes predating the arg.
        if not self.is_gated:
            kwargs["is_gated"] = False

        if self._cached_w13_views is None or self._cached_w2_views is None:
            self._cache_weight_lists()

        w13_list = self._cached_w13_views
        w2_list = self._cached_w2_views
        w13_weight_scale = self._cached_w13_scale_views
        w2_weight_scale = self._cached_w2_scale_views

        # Call the overloads by name. The overload packet tries other overloads first,
        # and a mismatch on a tensor argument (e.g. a float d_scale_hidden_states) formats
        # that tensor into the error message, which forces a device sync on every call.
        if self.w13_input_scale is None:
            x_fp8, x_scale = dynamic_quant(x)
            final_hidden_states = torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic(
                hidden_states=x_fp8,
                expert_routing_table=topk_ids.to(torch.int64),
                router_weights=topk_weights.to(x.dtype),
                w12=w13_list,
                w3=w2_list,
                d_scale_hidden_states=x_scale,
                d_scale_w12=w13_weight_scale,
                d_scale_w3=w2_weight_scale,
                permuted_weights=permuted_weights,
                activation=activation,
                experts_min=self.experts_min,
                experts_max=self.experts_max,
                **kwargs)
        else:
            x_scale = self.w13_input_scale.data
            # w2_input_scale should be List[Tensor] when static and fused
            w2_input_scale = [self.w2_input_scale[i] for i in range(self.num_experts)]
            x_fp8 = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / x_scale, False, False, torch.float8_e4m3fn)[0]
            final_hidden_states = torch.ops.hpu.mixture_of_experts.fp8_fused_weights(
                hidden_states=x_fp8,
                expert_routing_table=topk_ids.to(torch.int64),
                router_weights=topk_weights.to(x.dtype),
                w12=w13_list,
                w3=w2_list,
                d_scale_hidden_states=x_scale,
                d_scale_intermediate_hidden_states=w2_input_scale,
                d_scale_w12=w13_weight_scale,
                d_scale_w3=w2_weight_scale,
                permuted_weights=permuted_weights,
                activation=activation,
                experts_min=self.experts_min,
                experts_max=self.experts_max,
                **kwargs)

        return final_hidden_states


# fp8
def scaled_fp8_quant(
    input: torch.Tensor,
    scale: Optional[torch.Tensor] = None,
    num_token_padding: Optional[int] = None,
    scale_ub: Optional[torch.Tensor] = None,
    use_per_token_if_dynamic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize input tensor to FP8 and return quantized tensor and scale.
    This function supports both static and dynamic quantization: If you
    provide the scale, it will use static scaling and if you omit it,
    the scale will be determined dynamically. The function also allows
    optional padding of the output tensor for downstream kernels that
    will benefit from padding.
    Args:
        input: The input tensor to be quantized to FP8
        scale: Optional scaling factor for the FP8 quantization
        scale_ub: Optional upper bound for scaling factor in dynamic
            per token case
        num_token_padding: If specified, pad the first dimension
            of the output to at least this value.
        use_per_token_if_dynamic: Whether to do per_tensor or per_token
            in the dynamic quantization case.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The output tensor in FP8 and
            scaling factor.
    """
    if num_token_padding:
        shape = (max(num_token_padding, input.shape[0]), *input.shape[1:])
        output = torch.empty(shape, device=input.device, dtype=torch.float8_e4m3fn)
    else:
        output = torch.empty_like(input, dtype=torch.float8_e4m3fn)
    if scale is None:
        raise "dynamic scaled_fp8_quant not implemented for HPU"
        # TODO: calculate scale to match gaudi2 240 range instead of 448
    else:
        output = torch.ops.hpu.cast_to_fp8_v2(input, 1 / scale, False, False, dtype=torch.float8_e4m3fn)[0]

    return output, scale


def per_tensor_dequantize(tensor: torch.Tensor, inv_scale: Union[float, torch.Tensor]) -> torch.Tensor:
    device = tensor.device
    dtype = torch.bfloat16
    if is_hpu_gaudi2:
        # dequant on cpu to avoid nan on gaudi2
        tensor = tensor.to('cpu')

    fake_qweight = tensor.to(dtype).to(device)
    dq_weight = fake_qweight * inv_scale
    return dq_weight


def requantize_with_max_scale(weight: torch.Tensor, weight_scale: torch.Tensor,
                              logical_widths: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    # Max scale to be used for requanitzation.
    max_w_scale = weight_scale.max()
    # hw aligned
    if get_config().use_hpu_aligned_scale:
        max_w_scale = ConvertScaleToHwAligned().calc(max_w_scale)
    # QKV / MLP is fused in the on disk checkpoint if any of the
    # weight scales are still set to the default since we initialize
    # N weight scales for N shards but we only load 1 weight scale
    # from disk in this case. Skip requantization in this case (since)
    # we already are quantized with the single scale.
    # * Sample Model: nm-testing/Phi-3-mini-128k-instruct-FP8
    unfused_module_in_checkpoint = (weight_scale[-1] > torch.finfo(torch.float8_e4m3fn).min)

    # If unfused checkpoint, need requanize with the single scale.
    if unfused_module_in_checkpoint:
        start = 0
        for idx, logical_width in enumerate(logical_widths):
            # Skip any component with zero width.
            if logical_width == 0:
                continue
            end = start + logical_width
            weight_dq = per_tensor_dequantize(weight[start:end, :], weight_scale[idx])
            weight[start:end, :], _ = scaled_fp8_quant(weight_dq, max_w_scale)
            start = end

    return max_w_scale, weight


def process_fp8_weight_tensor_strategy(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    logical_widths: list[int],
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Process weights for tensor-wise quantization strategy."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        _maybe_pad_fp8_weight, )

    # Requantize with max scale
    weight_scale, weight = requantize_with_max_scale(
        weight=weight,
        weight_scale=weight_scale,
        logical_widths=logical_widths,
    )

    weight = _maybe_pad_fp8_weight(weight)
    return weight, weight_scale, input_scale


class MoeWNA16Matmul(torch.nn.Module):
    """
    Matmul wrapper for compressed int4 WNA16 format
    """

    def __init__(self):
        super().__init__()
        self.g_idx = None

    def set_weight_packed(self, weight_packed: torch.Tensor):
        self.weight_packed = weight_packed

    def set_weight_scale(self, weight_scale: torch.Tensor):
        self.weight_scale = weight_scale

    def set_zero_point(self, zero_point: torch.Tensor):
        self.zero_point = zero_point

    def set_g_idx(self, g_idx: torch.Tensor):
        self.g_idx = g_idx

    def get_dequant_weight(self):
        return torch.ops.hpu.convert_from_uint4(self.weight_packed, self.weight_scale, self.zero_point,
                                                self.weight_scale.dtype, self.g_idx)

    def forward(self, state, expert_id, w):
        raise NotImplementedError()


# Schema of int4_fused_weights once found. A miss is not cached: a lookup made
# before the bridge registered its ops must not disable the native int4 path for
# the rest of the process.
_CACHED_INT4_MOE_SCHEMA = None


def _int4_moe_schema():
    """Schema of the bridge's int4_fused_weights overload, or None if it has none."""
    global _CACHED_INT4_MOE_SCHEMA
    if _CACHED_INT4_MOE_SCHEMA is None:
        try:
            _CACHED_INT4_MOE_SCHEMA = torch.ops.hpu.mixture_of_experts.int4_fused_weights._schema
        except (AttributeError, RuntimeError):
            # Bridge predates the int4_fused_weights overload altogether.
            return None
    return _CACHED_INT4_MOE_SCHEMA


def int4_moe_native_available() -> bool:
    """Whether this bridge provides mixture_of_experts.int4_fused_weights at all."""
    return _int4_moe_schema() is not None


def int4_moe_supports_non_gated() -> bool:
    """Whether the bridge's int4_fused_weights overload takes is_gated.

    Without it the int4 kernel is gated-only, and non-gated experts need w1
    mirrored into w3 (see HPUCompressedTensorsWNA16MoEMethod._mirror_w1_into_w3).
    """
    schema = _int4_moe_schema()
    return schema is not None and any(arg.name == "is_gated" for arg in schema.arguments)


# compressed-tensors stores 4-bit codes as uint4b8 (value + 8), while
# int4_fused_weights reads signed two's-complement nibbles. (c - 8) & 0xF == c ^ 8
# for 4 bits, so a whole int32-packed word converts with one XOR by 0x88888888.
_UINT4B8_TO_INT4_XOR = -2004318072  # 0x88888888 as a signed int32


def rebias_uint4b8_to_int4_(packed: torch.Tensor) -> torch.Tensor:
    """In place: int32-packed uint4b8 codes -> signed int4 nibbles (self-inverse)."""
    # The bridge keeps an int scalar exact (int64/double, never float32) and
    # caches its device copy, so no mask tensor is built per call. no_grad lets
    # callers pass the Parameter itself instead of its .data.
    with torch.no_grad():
        return packed.bitwise_xor_(_UINT4B8_TO_INT4_XOR)


# The graph compiler reads its boolean variables as on only for these values.
_GC_ENV_TRUE = ("1", "true", "True")

# FP8 E4M3 (Gaudi3 FP8_143) maximum and the largest int4 code magnitude: the FP8
# dequant writes q * scale / w with |q| <= 8, so w must keep 8 * max|scale| / w <= 448.
_FP8_E4M3_MAX = 448.0
_INT4_ABS_MAX = 8.0
_WSCALE_MODES = ("layer", "model")
# w that vllm-gaudi itself exported to PT_HPU_MOE_INT4_FP8_WSCALE (model mode on a bridge
# without fp8_weight_scale), and the (op, w13 scales, w2 scales) divided by it. The value is
# process-wide, so a later model in the same process (a drafter) shares it, and raises it when
# its own scales need more.
_AUTO_WSCALE_EXPORTED: Optional[float] = None
_AUTO_WSCALE_EXPORTED_OPS: list = []


def int4_moe_fp8_weight_scale_mode() -> Optional[Union[float, str]]:
    """How the constant FP8 weight scale w of the W4A8 int4 MoE path is chosen.

    With PT_HPU_MOE_INT4_FP8_GEMM=1 the graph compiler dequantizes the int4 experts
    of mixture_of_experts.int4_fused_weights to FP8 and runs FP8 GEMMs. With a
    constant w it uses one FP8 weight scale for every expert of a layer instead of
    computing one per expert in the graph, and it reads the group scales as already
    divided by w, so the load divides them.

    Returns None when no constant w is used (FP8 path off, or
    VLLM_HPU_INT4_FP8_WSCALE_MODE=off: per-expert scales in the graph); a float when
    PT_HPU_MOE_INT4_FP8_WSCALE=<w> sets w by hand; otherwise "layer" (default: one w
    per MoE layer, computed from its group scales) or "model" (one w for the model).
    """
    if os.environ.get("PT_HPU_MOE_INT4_FP8_GEMM") not in _GC_ENV_TRUE:
        return None
    raw = os.environ.get("PT_HPU_MOE_INT4_FP8_WSCALE")
    if raw is not None and float(raw) != _AUTO_WSCALE_EXPORTED:
        # Parsed the way the graph compiler parses it: w <= 0 turns the constant scale off there.
        w = float(raw)
        if not w > 0:
            return None
        if math.isinf(w) or math.frexp(w)[0] != 0.5:
            raise ValueError(f"PT_HPU_MOE_INT4_FP8_WSCALE={raw!r} must be a power of two, so that dividing "
                             "the int4 group scales by it at load time is exact")
        return w
    mode = os.environ.get("VLLM_HPU_INT4_FP8_WSCALE_MODE", "layer").strip().lower()
    if mode in ("off", "none", "0", "false"):
        return None
    if mode not in _WSCALE_MODES:
        raise ValueError(f"VLLM_HPU_INT4_FP8_WSCALE_MODE={mode!r}: expected one of {_WSCALE_MODES} or 'off'")
    return mode


def int4_moe_fp8_weight_scale_for(amax: float) -> float:
    """The smallest power of two w with 8 * amax / w <= 448 (no FP8 saturation, exact division)."""
    if not (amax > 0 and math.isfinite(amax)):
        raise ValueError(f"int4 MoE group scales must have a finite positive maximum, got {amax}")
    return 2.0**math.ceil(math.log2(_INT4_ABS_MAX * amax / _FP8_E4M3_MAX))


def int4_moe_check_fp8_weight_scale(amax: float, w: float, what: str) -> None:
    """Refuse a w under which the largest dequantized weight would saturate FP8."""
    if _INT4_ABS_MAX * amax / w > _FP8_E4M3_MAX:
        raise ValueError(f"{what}: FP8 weight scale {w:g} saturates FP8: the largest dequantized weight "
                         f"8 * {amax:g} / {w:g} = {_INT4_ABS_MAX * amax / w:g} exceeds {_FP8_E4M3_MAX:g}; "
                         f"the smallest safe power of two is {int4_moe_fp8_weight_scale_for(amax):g}")


def int4_moe_packed_scales_enabled() -> bool:
    """PT_HPU_MOE_INT4_FP8_PACKED_SCALES (GAUDISW-254499 / GAUDISW-255019).

    Store the (already divided) bf16 group scales of every expert after its int4 code rows in
    one tensor, [K + 4 * K / group, N / 8] int32: one scale row of N bf16 is exactly 4 code
    rows of N / 2 bytes. The graph compiler then feeds the FP8 dequant from one multiplexer
    and inserts no scale memcpy before it. Needs the constant FP8 weight scale, a graph
    compiler that reads the variable and tpc_kernels with the *_hf8_packed dequant ISAs.
    """
    return os.environ.get("PT_HPU_MOE_INT4_FP8_PACKED_SCALES") in _GC_ENV_TRUE


def int4_moe_packed_scales_n_align() -> int:
    """Output width N (of w13 and of w2) a layer needs to be packed.

    The *_hf8_packed dequant ISA reads a scale vector (256 bytes) from one code row of N / 2
    bytes, so it needs N % 512 == 0; tpc_kernels with the *_hf8_packedq ISAs (quarter loads)
    take N % 128 == 0. The graph compiler cannot unpack a layer the dequant glue refuses, so
    a layer that does not fit stays unpacked. PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN=128
    with the packedq tpc_kernels; the default 512 is safe with both.
    """
    value = os.environ.get("PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN", "512")
    if value not in ("128", "256", "512"):
        raise ValueError(f"PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN={value!r}: expected 128, 256 or 512")
    return int(value)


def int4_moe_supports_fp8_weight_scale() -> bool:
    """Whether the bridge's int4_fused_weights overload takes fp8_weight_scale (a w per call)."""
    schema = _int4_moe_schema()
    return schema is not None and any(arg.name == "fp8_weight_scale" for arg in schema.arguments)


def finalize_int4_moe_fp8_weight_scale(model: torch.nn.Module) -> Optional[float]:
    """Model mode: one w for all MoE layers whose group scales are still undivided.

    Called once the model is loaded and on the device, before any graph compiles.
    Divides the pending group scales by the common w and hands w to every layer;
    on a bridge without fp8_weight_scale, it exports w to PT_HPU_MOE_INT4_FP8_WSCALE
    instead, which the graph compiler reads when it compiles. Returns w, or None
    when no layer is pending.
    """
    global _AUTO_WSCALE_EXPORTED
    ops = [m for m in model.modules() if isinstance(m, VllmMixtureOfExpertsOpWNA16) and m._int4_fp8_pending is not None]
    if not ops:
        return None
    amax = max(op._int4_fp8_pending[0] for op in ops)
    w = int4_moe_fp8_weight_scale_for(amax)
    per_call = int4_moe_supports_fp8_weight_scale()
    raised = False
    with torch.no_grad():
        if not per_call and _AUTO_WSCALE_EXPORTED is not None:
            # The process-wide value is already in use by an earlier model (graphs are not
            # compiled yet). Keep it when it is enough; otherwise raise it and rescale the
            # layers divided before, which stays exact: the ratio of two powers of two is one.
            if w <= _AUTO_WSCALE_EXPORTED:
                w = _AUTO_WSCALE_EXPORTED
            else:
                ratio = _AUTO_WSCALE_EXPORTED / w
                for op, w13_scale, w2_scale in _AUTO_WSCALE_EXPORTED_OPS:
                    w13_scale.mul_(ratio)
                    w2_scale.mul_(ratio)
                    op.fp8_weight_scale = w
                    op.refresh_packed_scales()
                    op._cache_weight_lists()
                raised = True
        for op in ops:
            _, w13_scale, w2_scale = op._int4_fp8_pending
            w13_scale.mul_(1.0 / w)  # exact: w is a power of two
            w2_scale.mul_(1.0 / w)
            op.fp8_weight_scale = w
            op._int4_fp8_pending = None
            op.pack_scales_into_codes()
            op._cache_weight_lists()
            if not per_call:
                _AUTO_WSCALE_EXPORTED_OPS.append((op, w13_scale, w2_scale))
    if not per_call:
        os.environ["PT_HPU_MOE_INT4_FP8_WSCALE"] = repr(w)
        _AUTO_WSCALE_EXPORTED = w
    # vLLM installs handlers on the "vllm" logger tree only, so log under it.
    logging.getLogger("vllm.gaudi.int4_moe").warning(
        "WNA16 MoE: W4A8 int4 path with one FP8 weight scale %g for %d MoE layers (max group scale %g)%s%s.", w,
        len(ops), amax, "" if per_call else ", exported to PT_HPU_MOE_INT4_FP8_WSCALE",
        f", raised for all {len(_AUTO_WSCALE_EXPORTED_OPS)} layers so far" if raised else "")
    return w


class VllmMixtureOfExpertsOpWNA16(torch.nn.Module):
    """ Mixture of Experts for compressed int4 WNA16

    Two execution paths, selected by the quant method:

    * native_int4=False: reconstruct every local expert with
      convert_from_uint4 and call the bf16 .fused_weights overload. The
      only option for checkpoints with g_idx.

    * native_int4=True: pass the packed int4 straight to
      .int4_fused_weights overload, so nothing is dequantized. Requires the codes
      rebiased to signed nibbles, which the quant method does once at load.
      Only this path can run non-gated experts natively (is_gated=False).
    """

    _packed_logged = False
    _packed_skip_logged = False

    def __init__(self, num_experts: int, experts_min: int = 0, experts_max: int = 8, native_int4: bool = False):
        super().__init__()
        self.w13_list = torch.nn.ModuleList([MoeWNA16Matmul() for _ in range(num_experts)])
        self.w2_list = torch.nn.ModuleList([MoeWNA16Matmul() for _ in range(num_experts)])
        max_expert_per_slice = 32
        self.num_experts = num_experts
        self.experts_min = experts_min
        self.experts_max = experts_max
        self.native_int4 = native_int4
        # False makes the int4 kernel skip the gate split+multiply, for non-gated
        # experts whose w13 is the single I-wide up-projection. Set by the quant
        # method; gated layers keep True and their kernel call is unchanged.
        self.is_gated = True
        # Set once the packed codes were rebiased to signed nibbles for the int4
        # kernel. convert_from_uint4 would then decode them wrongly, so the bf16
        # dequant path must refuse to run.
        self.codes_signed = False
        # Constant FP8 weight scale w of the W4A8 path, 0 = none. The group scales
        # are divided by it at load; it goes to the kernel when the bridge takes it.
        self.fp8_weight_scale = 0.0
        # Model mode: (max group scale, w13 scales, w2 scales) until
        # finalize_int4_moe_fp8_weight_scale divides them by the common w.
        self._int4_fp8_pending: Optional[tuple] = None
        # Packed scales (int4_moe_packed_scales_enabled): weak reference to the layer whose
        # w13/w2_weight_packed get the divided scales appended, set by the quant method;
        # code rows of (w13, w2) once packed.
        self._pack_layer = None
        self._packed_code_rows: Optional[tuple] = None
        self._cached_int4: Optional[tuple] = None
        if MAX_EXPERTS_PER_SLICE > 0:
            max_expert_per_slice = MAX_EXPERTS_PER_SLICE
        else:
            max_expert_per_slice = self.num_experts
        self.moe_n_slice = 1 if self.num_experts <= max_expert_per_slice \
                else self.num_experts // max_expert_per_slice
        self.num_expert_per_group = self.num_experts // self.moe_n_slice

    def supports_native_int4(self) -> tuple[bool, str]:
        """Whether these weights can be fed to int4_fused_weights on this runtime.

        Must hold before the quant method rebiases the codes: after that only the
        int4 kernel can read them.
        """

        if not int4_moe_native_available():
            return False, "this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights overload"
        # The overload takes no g_idx, so activation reordering cannot be
        # expressed. Silently dropping g_idx would corrupt output, so refuse.
        for name, mods in (("w13", self.w13_list), ("w2", self.w2_list)):
            if any(getattr(m, "g_idx", None) is not None for m in mods):
                return False, (f"{name} has g_idx set (actorder); int4_fused_weights has no g_idx argument")
        return True, ""

    def bind_expert_weights(self, layer: torch.nn.Module, with_g_idx: Optional[bool] = None) -> None:
        """(Re)point every per-expert tensor at the layer's registered Parameters.

        The per-expert tensors are plain-attribute views into the layer's stacked
        Parameters (w13_weight_packed, w13_weight_scale, ...), so all experts share
        one storage per Parameter. nn.Module.to() moves only the Parameters: after a
        CPU-first or INC load the views still point at the old storage, and the
        model runner's stray-tensor sweep would copy each of them to the device
        separately, a second full copy of the expert weights. Re-slicing them from
        the (moved) Parameters keeps a single copy.

        with_g_idx=None keeps whatever was bound before.
        """
        if with_g_idx is None:
            with_g_idx = any(getattr(m, "g_idx", None) is not None for m in self.w13_list)
        for expert_id in range(self.num_experts):
            w13, w2 = self.w13_list[expert_id], self.w2_list[expert_id]
            w13.set_weight_packed(layer.w13_weight_packed.data[expert_id])
            w2.set_weight_packed(layer.w2_weight_packed.data[expert_id])
            w13.set_weight_scale(layer.w13_weight_scale.data[expert_id])
            w2.set_weight_scale(layer.w2_weight_scale.data[expert_id])
            w13.set_zero_point(layer.w13_zero_point.data)
            w2.set_zero_point(layer.w2_zero_point.data)
            if with_g_idx:
                w13.set_g_idx(layer.w13_weight_g_idx.data[expert_id])
                w2.set_g_idx(layer.w2_weight_g_idx.data[expert_id])
        # Rebuild from the views just bound, never from stale ones.
        self._cached_int4 = None
        if self.native_int4:
            self._cache_weight_lists()

    def expert_weights_stale(self, layer: torch.nn.Module) -> bool:
        """Whether the per-expert views no longer alias the layer's Parameters."""

        def _storage_id(t: torch.Tensor) -> int:
            try:
                return t.untyped_storage().data_ptr()
            except Exception:
                return t.data_ptr()

        view = getattr(self.w13_list[0], "weight_packed", None) if self.num_experts else None
        param = getattr(layer, "w13_weight_packed", None)
        if not isinstance(view, torch.Tensor) or not isinstance(param, torch.Tensor):
            return False
        return _storage_id(view) != _storage_id(param)

    def _apply(self, fn, *args, **kwargs):
        # A device/dtype migration must not leave the cache pinning the tensors it
        # held before: they would stay alive next to the migrated copies (the
        # expert weights twice on the device) and feed stale weights to the
        # kernel. Drop it; bind_expert_weights rebuilds it once the per-expert
        # views point at the migrated Parameters (the model runner does that).
        self._cached_int4 = None
        return super()._apply(fn, *args, **kwargs)

    def _cache_weight_lists(self) -> None:
        """Freeze the per-expert packed-weight and scale tuples for the int4 path."""

        self._cached_int4 = (
            tuple(m.weight_packed for m in self.w13_list),
            tuple(m.weight_packed for m in self.w2_list),
            tuple(m.weight_scale for m in self.w13_list),
            tuple(m.weight_scale for m in self.w2_list),
        )

    @staticmethod
    def _scale_rows_as_codes(scale: torch.Tensor, n8: int) -> torch.Tensor:
        """[E, G, N] bf16 scales -> [E, 4 * G, N / 8] int32 rows, the same bytes (on the scales' device)."""
        e, g, n = scale.shape
        assert n == 8 * n8, (scale.shape, n8)
        return scale.data.cpu().contiguous().view(torch.int32).reshape(e, 4 * g, n8).to(scale.device)

    def pack_scales_into_codes(self) -> None:
        """Append every expert's (divided) group scales to its code rows, once w is final.

        w13/w2_weight_packed [E, K, N / 8] become [E, K + 4 * K / group, N / 8]; the scale
        Parameters stay as they are (the kernel gets them for their shape only, and a later
        rescale is copied from them by refresh_packed_scales). A no-op unless
        PT_HPU_MOE_INT4_FP8_PACKED_SCALES is set and the layer has a constant FP8 weight scale.
        A layer whose w13 or w2 output width N is not a multiple of
        int4_moe_packed_scales_n_align() stays unpacked (the graph compiler tells the two
        layouts apart by shape, so a plain layer keeps working).
        """
        layer = self._pack_layer() if self._pack_layer is not None else None
        if layer is None or self._packed_code_rows is not None or self.fp8_weight_scale <= 0:
            return
        align = int4_moe_packed_scales_n_align()
        widths = {name: 8 * getattr(layer, f"{name}_weight_packed").shape[2] for name in ("w13", "w2")}
        if any(n % align for n in widths.values()):
            if not VllmMixtureOfExpertsOpWNA16._packed_skip_logged:
                VllmMixtureOfExpertsOpWNA16._packed_skip_logged = True
                logging.getLogger("vllm.gaudi.int4_moe").warning(
                    "WNA16 MoE: group scales NOT packed for a layer with output widths w13 N=%d, w2 N=%d: "
                    "the packed-scales dequant needs N %% %d == 0 (PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN); "
                    "such layers keep the plain layout (logged once).", widths["w13"], widths["w2"], align)
            return
        rows = []
        with torch.no_grad():
            for name in ("w13", "w2"):
                codes = getattr(layer, f"{name}_weight_packed")
                scale = getattr(layer, f"{name}_weight_scale")
                k, groups = codes.shape[1], scale.shape[1]
                if k % groups or k // groups not in (32, 64, 128):
                    raise RuntimeError(f"WNA16 MoE: cannot pack {name} scales: {k} code rows, {groups} groups")
                packed = torch.cat([codes.data, self._scale_rows_as_codes(scale, codes.shape[2])], dim=1)
                setattr(layer, f"{name}_weight_packed", torch.nn.Parameter(packed, requires_grad=False))
                rows.append(k)
        self._packed_code_rows = tuple(rows)
        self.bind_expert_weights(layer)
        if not VllmMixtureOfExpertsOpWNA16._packed_logged:
            VllmMixtureOfExpertsOpWNA16._packed_logged = True
            logging.getLogger("vllm.gaudi.int4_moe").warning(
                "WNA16 MoE: W4A8 int4 path with the group scales packed after the codes "
                "(PT_HPU_MOE_INT4_FP8_PACKED_SCALES, one multiplexer per dequant).")

    def refresh_packed_scales(self) -> None:
        """Copy the scale Parameters into the packed tails again (after a model-mode rescale)."""
        layer = self._pack_layer() if self._pack_layer is not None else None
        if layer is None or self._packed_code_rows is None:
            return
        with torch.no_grad():
            for name, k in zip(("w13", "w2"), self._packed_code_rows):
                codes = getattr(layer, f"{name}_weight_packed")
                codes.data[:, k:, :].copy_(
                    self._scale_rows_as_codes(getattr(layer, f"{name}_weight_scale"), codes.shape[2]))

    def _forward_native_int4(self, x, topk_ids, topk_weights, permuted_weights, activation):
        """No dequantization: packed int4 goes straight to the fused kernel."""

        if self._cached_int4 is None:
            self._cache_weight_lists()
        w13_p, w2_p, w13_s, w2_s = self._cached_int4
        # Passed only when non-gated, so gated layers keep working on bridges
        # whose int4_fused_weights has no is_gated argument.
        extra = {} if self.is_gated else {"is_gated": False}
        if self._int4_fp8_pending is not None:
            raise RuntimeError("WNA16 MoE: the int4 group scales still wait for the model-wide FP8 weight scale; "
                               "finalize_int4_moe_fp8_weight_scale must run after the model is loaded")
        if self.fp8_weight_scale > 0 and int4_moe_supports_fp8_weight_scale():
            extra["fp8_weight_scale"] = self.fp8_weight_scale

        def call(lo, hi, sl):
            return torch.ops.hpu.mixture_of_experts.int4_fused_weights(
                hidden_states=x,
                expert_routing_table=topk_ids,
                router_weights=topk_weights,
                w12=list(w13_p[sl]),
                w3=list(w2_p[sl]),
                d_scale_w12=list(w13_s[sl]),
                d_scale_w3=list(w2_s[sl]),
                # No zero point: symmetric int4 needs none once the codes are
                # signed, and the overload rejects a packed int32 one.
                zero_point_w12=None,
                zero_point_w3=None,
                # Everything below is keyword-only in this overload's schema.
                permuted_weights=permuted_weights,
                activation=activation,
                experts_min=lo,
                experts_max=hi,
                # Codes are read as signed int4 nibbles, not compressed-tensors'
                # uint4b8 (value + 8) -- hence the rebias at load.
                is_signed=True,
                **extra,
            )

        if self.moe_n_slice == 1:
            return call(self.experts_min, self.experts_max, slice(None))

        final_hidden_states = None
        for i in range(self.moe_n_slice):
            sl = slice(i * self.num_expert_per_group, (i + 1) * self.num_expert_per_group)
            min_expert = self.experts_min + i * self.num_expert_per_group
            slice_out = call(min_expert, min_expert + self.num_expert_per_group - 1, sl)
            htorch.core.mark_step()
            final_hidden_states = slice_out if i == 0 else final_hidden_states + slice_out
        return final_hidden_states

    def forward(
        self,
        x,
        topk_ids,
        topk_weights,
        permuted_weights=True,
        activation="silu",
    ):
        activation = _as_activation_str(activation)

        if self.native_int4:
            return self._forward_native_int4(x, topk_ids, topk_weights, permuted_weights, activation)
        if self.codes_signed:
            raise RuntimeError("WNA16 MoE: the packed weights were rebiased to signed int4 for int4_fused_weights; "
                               "the bf16 dequantization path would decode them wrongly.")

        w13_list = []
        w2_list = []
        for j in range(self.num_experts):
            w13_list.append(self.w13_list[j].get_dequant_weight())
            w2_list.append(self.w2_list[j].get_dequant_weight())
        htorch.core.mark_step()

        if self.moe_n_slice == 1:
            return torch.ops.hpu.mixture_of_experts(hidden_states=x,
                                                    expert_routing_table=topk_ids,
                                                    router_weights=topk_weights,
                                                    w12=w13_list,
                                                    w3=w2_list,
                                                    permuted_weights=permuted_weights,
                                                    activation=activation,
                                                    experts_min=self.experts_min,
                                                    experts_max=self.experts_max)
        for i in range(self.moe_n_slice):
            w13_list_slice = w13_list[i * self.num_expert_per_group:(i + 1) * self.num_expert_per_group]
            w2_list_slice = w2_list[i * self.num_expert_per_group:(i + 1) * self.num_expert_per_group]
            min_expert = self.experts_min + i * self.num_expert_per_group
            max_expert = min_expert + self.num_expert_per_group - 1
            slice_final_hidden_states = torch.ops.hpu.mixture_of_experts(
                hidden_states=x,
                expert_routing_table=topk_ids,
                router_weights=topk_weights,
                w12=w13_list_slice,
                w3=w2_list_slice,
                permuted_weights=permuted_weights,
                activation=activation,
                experts_min=min_expert,
                experts_max=max_expert,
            )
            htorch.core.mark_step()
            if i == 0:
                final_hidden_states = slice_final_hidden_states
            else:
                final_hidden_states += slice_final_hidden_states
        return final_hidden_states


# MXFP4 MoE op calls of VllmMixtureOfExpertsOpMXFP4. The ops only run in graph mode: an eager caller wraps them in
# torch.compile, a caller inside a compiled region traces them into its graph (see _get_compiled_forward).
def _mxfp4_bias_fused_fwd(hidden_states, expert_routing_table, router_weights, w12_list, w3_list, w12_bias, w3_bias,
                          d_scale_w12, d_scale_w3, block_size, experts_min, experts_max, chunk_size, total_experts,
                          alpha, limit):
    return torch.ops.hpu.mixture_of_experts.bias_mxfp4_fused_weights(
        hidden_states,
        expert_routing_table,
        router_weights,
        w12_list,
        w3_list,
        w12_bias,
        w3_bias,
        d_scale_w12,
        d_scale_w3,
        block_size=block_size,
        permuted_weights=True,
        experts_min=experts_min,
        experts_max=experts_max,
        is_fp4=True,
        chunk_size=chunk_size,
        total_experts=total_experts,
        alpha=alpha,
        limit=limit,
    )


def _mxfp4_fused_fwd(hidden_states, expert_routing_table, router_weights, w12_list, w3_list, d_scale_w12, d_scale_w3,
                     block_size, activation, experts_min, experts_max, chunk_size, total_experts):
    return torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights(
        hidden_states,
        expert_routing_table,
        router_weights,
        w12_list,
        w3_list,
        d_scale_w12,
        d_scale_w3,
        block_size=block_size,
        permuted_weights=True,
        activation=activation,
        experts_min=experts_min,
        experts_max=experts_max,
        is_fp4=True,
        chunk_size=chunk_size,
        total_experts=total_experts,
    )


class MoeMXFP4Matmul(torch.nn.Module):
    """Weight holder for packed MXFP4 weights + E8M0 scales (+ optional bias)."""

    def __init__(self):
        super().__init__()
        self.bias = None

    def set_weight(self, w: torch.Tensor):
        """w: packed uint8 tensor, shape (rows, ceil(cols/2))."""
        self.weight = w

    def set_scale(self, s: torch.Tensor):
        """s: uint8 E8M0 scale tensor, shape (rows, ceil(cols/32))."""
        self.scale = s

    def set_bias(self, b: torch.Tensor):
        """b: bf16 per-expert bias (GPT-OSS SwiGLU-OAI), shape (out_features,)."""
        self.bias = b


_mxfp4_moe_op_logged = False


def _log_mxfp4_moe_op_once(in_graph_call: bool) -> None:
    """Log once per process whether the Kimi-K3 in-graph call gate is on for the MXFP4 MoE op."""
    global _mxfp4_moe_op_logged
    if not _mxfp4_moe_op_logged:
        _mxfp4_moe_op_logged = True
        # vLLM installs handlers on the "vllm" logger tree only, so the logger must live under it.
        logging.getLogger("vllm.gaudi.kimi_patches").debug(
            "VllmMixtureOfExpertsOpMXFP4 built (first layer in this process): in_graph_call=%s", in_graph_call)


class VllmMixtureOfExpertsOpMXFP4(VllmMixtureOfExpertsOpBase):
    """Native MXFP4 MOE op using torch.ops.hpu.mixture_of_experts.mxfp4_fused_weights.

    Weights are stored in packed uint8 MXFP4 format (2 FP4 E2M1 values per byte)
    with uint8 E8M0 scales (one per group of 32 elements). The native TPC kernel
    performs dequantization on-the-fly during the MOE computation.

    IMPORTANT: The mxfp4 ops have frontend_blocklist: [eager], meaning they can
    only execute through the graph compilation path (torch.compile with hpu_backend).
    The forward() method is decorated accordingly.
    """

    def __init__(self,
                 global_num_experts: int,
                 num_total_experts: int,
                 experts_min: int = 0,
                 experts_max: int = 8,
                 block_size: int = 32,
                 has_bias: bool = False,
                 alpha: float = 1.702,
                 limit: float = 7.0,
                 dispatch_fn: Callable[[torch.Tensor], torch.Tensor] = None,
                 in_graph_call: bool = False):
        super().__init__(global_num_experts, num_total_experts, experts_min, experts_max, None, dispatch_fn)
        self.block_size = block_size
        # Set for Kimi-K3 layers only: inside a compiled region call the op directly (see _get_compiled_forward).
        self.in_graph_call = in_graph_call
        if in_graph_call:
            _log_mxfp4_moe_op_once(in_graph_call)
        # GPT-OSS SwiGLU-OAI: per-expert bias on both projections + alpha/limit.
        # When has_bias is set, the op applies gpt_swiglu (clamp ±limit, alpha-silu)
        # internally and the "activation" string is ignored.
        self.has_bias = has_bias
        self.alpha = alpha
        self.limit = limit
        self.w13_list = torch.nn.ModuleList([MoeMXFP4Matmul() for _ in range(num_total_experts)])
        self.w2_list = torch.nn.ModuleList([MoeMXFP4Matmul() for _ in range(num_total_experts)])

        self._cached_w13_views = None
        self._cached_w2_views = None
        self._cached_w13_scale_views = None
        self._cached_w2_scale_views = None
        self._cached_w13_bias_views = None
        self._cached_w2_bias_views = None
        self._compiled_forward = None

    def _cache_weight_lists(self):
        experts_range = range(self.num_experts)
        self._cached_w13_views = tuple(self.w13_list[i].weight for i in experts_range)
        self._cached_w2_views = tuple(self.w2_list[i].weight for i in experts_range)
        self._cached_w13_scale_views = tuple(self.w13_list[i].scale for i in experts_range)
        self._cached_w2_scale_views = tuple(self.w2_list[i].scale for i in experts_range)
        if self.has_bias:
            self._cached_w13_bias_views = tuple(self.w13_list[i].bias for i in experts_range)
            self._cached_w2_bias_views = tuple(self.w2_list[i].bias for i in experts_range)
        else:
            self._cached_w13_bias_views = None
            self._cached_w2_bias_views = None

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                              error_msgs):
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
                                      error_msgs)
        self._cache_weight_lists()

    def _apply(self, fn):
        ret = super()._apply(fn)
        self._cache_weight_lists()
        return ret

    def _get_compiled_forward(self):
        # Kimi-K3 (in_graph_call): inside a compiled region call the op directly. Building the nested torch.compile
        # wrapper there is a graph break ('torch.compile call with > 1 args'), and Dynamo keeps the frames split at
        # that break for every layer traced before the wrapper existed, even after it is cached. Other models keep
        # the upstream behaviour (nested wrapper), which is faster for them.
        if self.in_graph_call and torch.compiler.is_compiling():
            return _mxfp4_bias_fused_fwd if self.has_bias else _mxfp4_fused_fwd
        if self._compiled_forward is None:
            fwd = _mxfp4_bias_fused_fwd if self.has_bias else _mxfp4_fused_fwd
            self._compiled_forward = torch.compile(fwd, backend="hpu_backend")
        return self._compiled_forward

    def forward(self, hidden_states, expert_routing_table, router_weights, permuted_weights=True, activation="silu"):
        tokens_num, _ = hidden_states.shape
        activation = _as_activation_str(activation)
        kwargs = self._get_extra_kwargs(tokens_num)
        chunk_size = kwargs.get("chunk_size", 0)
        total_experts = kwargs.get("total_experts", 0)

        if self._cached_w13_views is None or self._cached_w2_views is None:
            self._cache_weight_lists()

        w13_list = self._cached_w13_views
        w2_list = self._cached_w2_views
        w13_scale = self._cached_w13_scale_views
        w2_scale = self._cached_w2_scale_views

        # expert_routing_table must be int32 for the mxfp4 op
        if expert_routing_table.dtype != torch.int32:
            expert_routing_table = expert_routing_table.to(torch.int32)

        compiled_fwd = self._get_compiled_forward()
        if self.has_bias:
            return compiled_fwd(
                hidden_states,
                expert_routing_table,
                router_weights,
                w13_list,
                w2_list,
                self._cached_w13_bias_views,
                self._cached_w2_bias_views,
                w13_scale,
                w2_scale,
                self.block_size,
                self.experts_min,
                self.experts_max,
                chunk_size,
                total_experts,
                self.alpha,
                self.limit,
            )
        return compiled_fwd(
            hidden_states,
            expert_routing_table,
            router_weights,
            w13_list,
            w2_list,
            w13_scale,
            w2_scale,
            self.block_size,
            activation,
            self.experts_min,
            self.experts_max,
            chunk_size,
            total_experts,
        )


def oot_get_quantization_config(quantization: str) -> QuantizationConfig:
    from .quant import _FakeINCConfig
    if quantization == "inc":
        return _FakeINCConfig
    return vllm_get_quantization_config(quantization)


vllm_quant.get_quantization_config = oot_get_quantization_config
