from collections.abc import Callable
from enum import Enum
from functools import partial
import os
from typing import Union

from vllm.model_executor.layers.fused_moe.runner.moe_runner import (
    MoERunner as MoERunnerBase, )
import torch
import vllm
import vllm.envs as envs
from vllm.config import get_current_vllm_config, get_current_vllm_config_or_none
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory as FusedMoE
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import (
    CustomRoutingRouter, )
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter, )
from vllm.model_executor.layers.fused_moe.router.fused_moe_router import (
    FusedMoERouter, )
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter, )
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter, )
from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import (
    RoutingSimulatorRouter, )
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import (
    ZeroExpertRouter, )
import vllm_gaudi.envs as gaudi_envs
from vllm_gaudi.extension.logger import logger as init_logger
from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOp
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.kimi_k3_gate import current_config_is_kimi_k3
from vllm_gaudi.ops.hpu_grouped_topk_router import enable_kimi_k3_grouped_topk
from vllm_gaudi.utils import has_quant_config
from vllm_gaudi.v1.worker.hpu_dp_utils import dispatch_hidden_states, dispatch_tensor, get_hpu_dp_metadata

logger = init_logger()

# Map model activation names to the activation strings the Gaudi fused-MoE op's
# MoeActivationMode_t enum accepts. The synapse MoE kernel enumerates "gelu" (and
# silu/selu) but NOT "gelu_tanh"; the Gaudi gelu TPC kernel is itself the tanh
# approximation (tpc_kernels .../gelu_f16.c uses tanh_f16), so HF's
# gelu_pytorch_tanh / gelu_tanh map to the op's "gelu" (the ~1e-3 exact-vs-tanh
# difference does not affect inference). Without this, Gemma4's MoE aborts at
# warmup_graphs with: Activation "gelu_tanh" not found among MoeActivationMode_t.
_MOE_ACTIVATION_ALIASES = {
    "gelu_tanh": "gelu",
    "gelu_pytorch_tanh": "gelu",
    "gelu_new": "gelu",
    "quick_gelu": "gelu",
    # Non-gated squared-ReLU (Nemotron-H). The model's activation config value is
    # "relu2_no_mul"; the Habana MoeActivationMode_t enum spells it "relu2". The
    # no-gate/no-multiply behaviour is selected separately via is_gated=False
    # (see VllmMixtureOfExpertsOpFP8PerChannel), not by this activation name.
    "relu2_no_mul": "relu2",
}


def _normalize_moe_activation(activation):
    act = activation.value if isinstance(activation, Enum) else activation
    if act == "situ":
        from vllm_gaudi.ops.hpu_situ_moe import situ_fused_alias
        return situ_fused_alias() or act
    return _MOE_ACTIVATION_ALIASES.get(act, act)


# Activation string used by MiniMax-M3 experts. The Habana fused-MoE kernel
# (torch.ops.hpu.mixture_of_experts) only supports silu/gelu, so this
# activation is computed unfused in PyTorch instead (see _unfused_swigluoai_moe).
_SWIGLU_OAI_ACTIVATION = "swigluoai_uninterleave"

# The unfused SwiGLU-OAI dense expert pass materializes [E_local, T, 2*I]
# intermediates. For large prompt buckets (T up to the max batched-token bucket)
# a single such graph exceeds the Synapse compiler's limits and fails to compile
# with ``synStatus 26 [Generic failure]``. Tiling the token dimension bounds the
# size of every fused graph/op while keeping the math and per-tile shapes static,
# which the HPU graph compiler requires. Tunable via env for large-prompt tuning.
_SWIGLU_OAI_TOKEN_TILE = gaudi_envs.VLLM_MINIMAX_M3_MOE_TOKEN_TILE


def _unfused_swigluoai_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    limit: float | None,
) -> torch.Tensor:
    """Unfused expert MLP with SwiGLU-OAI activation for MiniMax-M3 on HPU.

    Replaces a single ``moe_op(x, topk_ids, topk_weights, activation=...)`` fused
    call for the ``swigluoai_uninterleave`` activation (unsupported by the Habana
    MoE kernel). Returns the same per-rank (pre-all-reduce) partial as the fused
    op, so the surrounding MoERunner reduction/combine pipeline is unchanged.

    A dense pass is used (every token through every local expert, masked by the
    routing weight) to keep static shapes, which the HPU graph compiler requires
    -- data-dependent gather/indexing would produce dynamic shapes. It is
    vectorized as a sync-free expert-chunked ``bmm`` over the stacked expert
    weights rather than a per-expert Python loop: the loop issues one matmul per
    expert and serializes the HPU graph (~0.3-1.4 tok/s), while the chunked
    ``bmm`` batches experts with static shapes (~11 tok/s). The SwiGLU-OAI
    activation is computed in fp32 for accuracy (matches
    ``minimax_m3_sparse.swiglu_oai``).

    Args:
        layer: the ``FusedMoE``/``RoutedExperts`` layer. Reads the stacked
            per-rank expert weights ``layer.w13_weight`` [E_local, 2*I, H] and
            ``layer.w2_weight`` [E_local, H, I] (the same tensors that seed
            ``moe_op.w13_list``) and ``layer.moe_config.ep_rank`` /
            ``layer.local_num_experts`` for this rank's expert-id offset.
        x: [T, H] flattened activations.
        topk_ids: [T, K] selected (global) expert ids.
        topk_weights: [T, K] routing weights.
    """
    w13 = layer.w13_weight  # [E_local, 2*I, H]
    w2 = layer.w2_weight  # [E_local, H, I]
    # First global expert id owned by this (EP) rank; matches the experts_min
    # that process_weights_after_loading passes to VllmMixtureOfExpertsOp.
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)

    e_local = w13.shape[0]
    d = w13.shape[1] // 2
    hidden = x.shape[-1]
    tokens = x.shape[0]

    # Per-(token, local-expert) combine weight, computed sync-free via scatter
    # (no host sync, unlike an ``== expert_id`` comparison inside a Python loop).
    local_ids = topk_ids - experts_min  # [T, K]
    in_range = (local_ids >= 0) & (local_ids < e_local)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids))
    gate_w = x.new_zeros(tokens, e_local, dtype=torch.float32)
    gate_w.scatter_add_(
        1,
        safe_ids,
        torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).to(torch.float32),
    )

    # Dense experts via expert-chunked bmm (static shapes, no host sync). Only
    # this rank's local experts contribute; cross-rank combine happens outside.
    # The token dimension is tiled so no single fused graph materializes the full
    # [E_local, T, 2*I] intermediate (which overflows the Synapse compiler and
    # fails with synStatus 26 for large prompt buckets); per-tile shapes stay
    # static and tiles are concatenated back into the original [T, H] output.
    chunk = 32
    token_tile = _SWIGLU_OAI_TOKEN_TILE
    if token_tile <= 0 or token_tile >= tokens:
        token_tile = tokens
    out_tiles = []
    for tstart in range(0, tokens, token_tile):
        tend = min(tstart + token_tile, tokens)
        xt = x[tstart:tend]  # [t, H]
        t = xt.shape[0]
        acc = torch.zeros_like(xt)  # [t, H]
        for start in range(0, e_local, chunk):
            end = min(start + chunk, e_local)
            c = end - start
            w13c = w13[start:end].transpose(1, 2)  # [c, H, 2I]
            w2c = w2[start:end].transpose(1, 2)  # [c, I, H]
            xe = xt.unsqueeze(0).expand(c, t, hidden)  # [c, t, H]
            h = torch.bmm(xe, w13c)  # [c, t, 2I]
            # SwiGLU-OAI in fp32 for accuracy: gate=first half, up=second half.
            g = h[..., :d].float()
            u = h[..., d:].float()
            if limit is not None:
                g = g.clamp(max=limit)
                u = u.clamp(min=-limit, max=limit)
            act = (g * torch.sigmoid(alpha * g) * (u + beta)).to(x.dtype)  # [c, t, I]
            y = torch.bmm(act, w2c)  # [c, t, H] per-rank partial
            gate_wc = gate_w[tstart:tend, start:end].t().unsqueeze(-1)  # [c, t, 1]
            acc = acc + (y.float() * gate_wc).sum(0).to(x.dtype)
        out_tiles.append(acc)
    return out_tiles[0] if len(out_tiles) == 1 else torch.cat(out_tiles, dim=0)


# --- Decode-time expert gather (bandwidth reduction) -------------------------
# The dense pass above reads EVERY local expert's weights for every token
# (E_local expert-weight reads) even though each token routes to only top_k
# experts. At small token counts (single-stream / low-concurrency decode) the
# number of DISTINCT local experts the batch touches is at most ``tokens * K``,
# which can be far below E_local. This path gathers only those experts' weights
# via ``index_select`` so only ``G = min(E_local, tokens * K)`` experts stream
# from HBM instead of E_local -- up to ``E_local / G`` fewer expert-weight
# bytes/token, the dominant single-stream decode cost.
#
# Static shapes (HPU graph-compiler requirement): ``G`` is a function of the
# static (bucketed) token count, so every shape is fixed per warmup bucket and
# the decode-bucket graphs compile once during warmup (no per-step recompile).
# Because the number of distinct hit experts is provably ``<= tokens * K <= G``,
# every routed expert is always included -- no token is ever dropped and there
# is NO data-dependent overflow branch. Gathering ids sorted ascending makes the
# per-token expert accumulation order identical to the dense index-order pass
# (padding experts contribute exactly +0.0), so the result is numerically
# identical to ``_unfused_swigluoai_moe`` (bit-exact; validated).
#
# Enabled by default for MiniMax-M3 low-concurrency decode. Set
# VLLM_MINIMAX_M3_MOE_DECODE_GATHER=0 to use the dense expert pass instead.
_MOE_DECODE_GATHER = gaudi_envs.VLLM_MINIMAX_M3_MOE_DECODE_GATHER
# Only gather when the batch is at most this many tokens (bounds gather to the
# low-concurrency decode regime where it wins; above it the dense pass is used).
_MOE_GATHER_MAX_TOKENS = gaudi_envs.VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS


def _gather_swigluoai_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    limit: float | None,
) -> torch.Tensor:
    """Expert-gather SwiGLU-OAI MLP: compute only the routed experts.

    Numerically identical to :func:`_unfused_swigluoai_moe` (same per-rank,
    pre-all-reduce partial; same fp32 SwiGLU-OAI math and expert accumulation
    order) but reads only ``G = min(E_local, tokens * K)`` expert weights from
    HBM instead of all ``E_local``. See the module comment above for the
    static-shape / no-drop / bit-exactness argument.
    """
    w13 = layer.w13_weight  # [E_local, 2*I, H]
    w2 = layer.w2_weight  # [E_local, H, I]
    experts_min = int(layer.moe_config.ep_rank * layer.local_num_experts)

    e_local = w13.shape[0]
    d = w13.shape[1] // 2
    hidden = x.shape[-1]
    tokens = x.shape[0]
    k = topk_ids.shape[-1]

    # Static gathered-expert count (>= number of distinct hit experts).
    g = min(e_local, tokens * k)

    # Per-(token, local-expert) combine weight, identical to the dense pass.
    local_ids = topk_ids - experts_min  # [T, K]
    in_range = (local_ids >= 0) & (local_ids < e_local)
    safe_ids = torch.where(in_range, local_ids, torch.zeros_like(local_ids))
    gate_w = x.new_zeros(tokens, e_local, dtype=torch.float32)
    gate_w.scatter_add_(
        1,
        safe_ids,
        torch.where(in_range, topk_weights, torch.zeros_like(topk_weights)).to(torch.float32),
    )

    # Pick the G local experts to compute (sorted ascending so the per-token
    # accumulation order matches the dense index-order pass -> bit-exact).
    hit = (gate_w > 0).to(torch.float32).sum(0)  # [E_local]
    gather_ids = torch.topk(hit, g, sorted=False).indices  # [G]
    gather_ids, _ = torch.sort(gather_ids)  # ascending ids

    w13_g = w13.index_select(0, gather_ids)  # [G, 2I, H]
    w2_g = w2.index_select(0, gather_ids)  # [G, H, I]
    gate_wg = gate_w.index_select(1, gather_ids)  # [T, G]

    # Expert MLP over the gathered experts (static shapes, no host sync).
    xe = x.unsqueeze(0).expand(g, tokens, hidden)  # [G, T, H]
    h = torch.bmm(xe, w13_g.transpose(1, 2))  # [G, T, 2I]
    gg = h[..., :d].float()
    uu = h[..., d:].float()
    if limit is not None:
        gg = gg.clamp(max=limit)
        uu = uu.clamp(min=-limit, max=limit)
    act = (gg * torch.sigmoid(alpha * gg) * (uu + beta)).to(x.dtype)  # [G, T, I]
    y = torch.bmm(act, w2_g.transpose(1, 2))  # [G, T, H] partial

    # Match the dense pass's accumulation EXACTLY so the result is bit-identical:
    # _unfused_swigluoai_moe sums experts within each 32-expert index chunk in
    # fp32, rounds that partial to bf16, then accumulates across chunks in bf16.
    # Reproduce the same chunk grouping + rounding here (gathered experts are
    # grouped by their original index // chunk; experts absent from a chunk
    # contribute exact +0.0, which never perturbs an fp sum).
    cont = y.float() * gate_wg.t().unsqueeze(-1)  # [G, T, H] fp32
    chunk = 32
    chunk_of = torch.div(gather_ids, chunk, rounding_mode="floor")  # [G]
    acc = x.new_zeros(tokens, hidden)  # [T, H] bf16
    n_chunks = (e_local + chunk - 1) // chunk
    for c in range(n_chunks):
        m = (chunk_of == c).to(cont.dtype)  # [G]
        acc = acc + (cont * m[:, None, None]).sum(0).to(x.dtype)
    return acc


def _swigluoai_moe(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    alpha: float,
    beta: float,
    limit: float | None,
) -> torch.Tensor:
    """Dispatch SwiGLU-OAI experts: gather only routed experts at small token
    counts (low-concurrency decode), else the dense pass. Both return the
    identical per-rank partial; the split is purely a bandwidth optimization.
    """
    tokens = x.shape[0]
    k = topk_ids.shape[-1]
    e_local = layer.w13_weight.shape[0]
    if (_MOE_DECODE_GATHER and tokens <= _MOE_GATHER_MAX_TOKENS and tokens * k < e_local):
        return _gather_swigluoai_moe(layer, x, topk_ids, topk_weights, alpha=alpha, beta=beta, limit=limit)
    return _unfused_swigluoai_moe(layer, x, topk_ids, topk_weights, alpha=alpha, beta=beta, limit=limit)


def model_has_quant_config() -> bool:
    """Whether the active model runs with a MoE quantization config.

    After upstream PR #41184 the ``layer`` reaching ``apply_monolithic`` is a
    ``RoutedExperts`` instance, which no longer carries ``vllm_config`` (that
    field belonged to the old top-level ``FusedMoE``). The model config must
    therefore be resolved from the global vLLM config instead of off ``layer``.

    This MUST be called at build time (e.g. in ``__init__`` /
    ``process_weights_after_loading``), where the vLLM config context is set:
    the result is static per run, so callers cache it and read the cached flag
    on the forward hot path. ``get_current_vllm_config_or_none`` is used so the
    function degrades to ``False`` instead of raising if no context is active.

    Returns:
        ``True`` when the active model config declares a MoE quant config.
    """
    vllm_config = get_current_vllm_config_or_none()
    model_config = vllm_config.model_config if vllm_config is not None else None
    return model_config is not None and has_quant_config(model_config)


def is_plain_softmax_topk(layer) -> bool:
    """Whether the layer routes with plain renormalized softmax top-k.

    The monolithic apply paths compute this routing inline. Any other routing
    (grouped top-k, custom routing, non-softmax scoring, a score correction
    bias or no renormalization) must go through ``select_experts_from_routed``.
    """
    return (not layer.use_grouped_topk and getattr(layer, "custom_routing_function", None) is None
            and getattr(layer, "scoring_func", "softmax") == "softmax"
            and getattr(layer, "e_score_correction_bias", None) is None and getattr(layer, "renormalize", True))


def _topk_routing(layer, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-grouped top-k routing with optional score correction bias.

    Matches upstream ``fused_topk_bias``: the bias only affects which experts
    are selected, the routing weights are the unbiased scores.
    """
    scoring_func = getattr(layer, "scoring_func", "softmax")
    logits = router_logits.float()
    if scoring_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    elif scoring_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        raise ValueError(f"Unsupported scoring function for non-grouped top-k routing: {scoring_func}")

    bias = getattr(layer, "e_score_correction_bias", None)
    if bias is None:
        topk_weights, topk_ids = torch.topk(scores, layer.top_k, dim=-1)
    else:
        topk_ids = torch.topk(scores + bias.float().unsqueeze(0), layer.top_k, dim=-1)[1]
        topk_weights = scores.gather(1, topk_ids)

    if layer.renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if layer.routed_scaling_factor != 1.0:
        topk_weights = topk_weights * layer.routed_scaling_factor
    return topk_weights, topk_ids.to(torch.int32)


def select_experts_from_routed(layer, hidden_states: torch.Tensor,
                               router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Route tokens to experts for every routing that is not plain softmax top-k.

    After upstream PR #41184 the ``layer`` passed to ``apply_monolithic`` is a
    ``RoutedExperts`` instance, which no longer owns a ``.router`` object (the
    router moved onto ``MoERunner``). ``RoutedExperts`` does, however, carry all
    the routing parameters, so we reproduce upstream's behaviour via the
    standalone ``select_experts`` helper. It is imported lazily because
    ``router.cpu_router`` pulls CPU custom ops from ``vllm._custom_ops`` at
    module import time.

    Upstream PR #55355 relocated ``select_experts`` from
    ``fused_moe.experts.cpu_moe`` to ``fused_moe.router.cpu_router`` (the
    signature is unchanged; the module split factored CPU MoE routing out of
    the monolithic experts file).

    Args:
        layer: The ``RoutedExperts`` instance holding the routing parameters.
        hidden_states: Flattened input activations.
        router_logits: Gate logits for the current tokens.

    Returns:
        A ``(topk_weights, topk_ids)`` tuple.
    """
    # Models hand the runner a placeholder ``router_logits`` (== hidden_states)
    # and expect the runner to overwrite it with the gate output. If that step
    # is skipped the placeholder reaches expert selection and only fails later,
    # deep inside the routing kernels, as an opaque broadcast error.
    num_experts = layer.moe_config.num_logical_experts
    if router_logits.size(-1) != num_experts:
        raise RuntimeError(f"Router logits have {router_logits.size(-1)} columns but the layer routes to "
                           f"{num_experts} experts; the MoE gate was not applied to the hidden states.")

    # ``select_experts`` only handles plain softmax for non-grouped top-k.
    if not layer.use_grouped_topk and getattr(layer, "custom_routing_function", None) is None:
        return _topk_routing(layer, router_logits)

    from vllm.model_executor.layers.fused_moe.router.cpu_router import select_experts

    return select_experts(
        hidden_states=hidden_states,
        router_logits=router_logits,
        top_k=layer.top_k,
        use_grouped_topk=layer.use_grouped_topk,
        renormalize=layer.renormalize,
        topk_group=layer.topk_group,
        num_expert_group=layer.num_expert_group,
        custom_routing_function=layer.custom_routing_function,
        scoring_func=layer.scoring_func,
        routed_scaling_factor=layer.routed_scaling_factor,
        e_score_correction_bias=layer.e_score_correction_bias,
    )


@UnquantizedFusedMoEMethod.register_oot
class HPUUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """MoE method without quantization."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_dispatch_fn = get_config().use_dispatch_fn
        # Snapshot the (static) quant-config flag while the vLLM config context
        # is set; the forward hot path reads this cached value instead.
        self.has_moe_quant_config = model_has_quant_config()
        torch.hpu.synchronize()
        vllm_config = get_current_vllm_config()
        self.model_type = None
        if (vllm_config is not None and vllm_config.model_config is not None
                and vllm_config.model_config.hf_config is not None):
            self.model_type = vllm_config.model_config.hf_config.model_type

        # SwiGLU-OAI activation params (MiniMax-M3). Cached here (config context
        # active) and read on the forward hot path when the fused kernel cannot
        # provide the activation. Falls back to the MiniMax-M3 defaults.
        tc = None
        if vllm_config is not None and vllm_config.model_config is not None:
            tc = getattr(vllm_config.model_config, "hf_text_config", None)
            if tc is None:
                tc = vllm_config.model_config.hf_config
        self.swiglu_alpha = float(getattr(tc, "swiglu_alpha", 1.702))
        self.swiglu_beta = float(getattr(tc, "swiglu_beta", 1.0))
        _limit = getattr(tc, "swiglu_limit", 7.0)
        self.swiglu_limit = None if _limit is None else float(_limit)

    def _select_monolithic(self) -> Callable:
        """Overriding base method"""
        return self.apply_monolithic

    @property
    def is_monolithic(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        # custom handling for HPU
        num_experts = layer.local_num_experts
        ep_shift = layer.moe_config.ep_rank * num_experts
        has_bias = hasattr(layer, "w13_bias") and hasattr(layer, "w2_bias")

        experts_min, experts_max = ep_shift, num_experts + ep_shift - 1

        if layer.moe_config.dp_size > 1 and self.use_dispatch_fn:
            dispatch_fn = partial(dispatch_hidden_states, is_sequence_parallel=layer.moe_config.is_sequence_parallel)
        else:
            dispatch_fn = None

        bias = has_bias if has_bias is True else None

        is_bf16 = getattr(layer, "w13_weight", None) is not None and layer.w13_weight.dtype == torch.bfloat16

        is_unquantized = not self.has_moe_quant_config

        cache_weight_lists = bool(is_bf16 and is_unquantized)

        # Pass cache flag into moe_op (requires ops.py __init__ signature update)
        layer.moe_op = VllmMixtureOfExpertsOp(layer.global_num_experts, num_experts, experts_min, experts_max, bias,
                                              dispatch_fn)

        for expert_id in range(layer.local_num_experts):
            layer.moe_op.w13_list[expert_id].set_weight(layer.w13_weight.data[expert_id])
            layer.moe_op.w2_list[expert_id].set_weight(layer.w2_weight.data[expert_id])
            if has_bias:
                layer.moe_op.w13_list[expert_id].set_bias(layer.w13_bias.data[expert_id])
                layer.moe_op.w2_list[expert_id].set_bias(layer.w2_bias.data[expert_id])

        # Build cache once AFTER weights/bias are set (BF16 + unquantized only)
        if cache_weight_lists and hasattr(layer.moe_op, "_cache_weight_lists"):
            layer.moe_op._cache_weight_lists()

    def apply_monolithic(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs,
    ):
        input_shape = x.shape
        x = x.view(-1, x.shape[-1])
        if not is_plain_softmax_topk(layer):
            topk_weights, topk_ids = select_experts_from_routed(layer, x, router_logits)
        else:
            import torch.nn.functional as F

            if self.model_type == "gpt_oss":
                topk_weights, topk_ids = torch.topk(router_logits, layer.top_k, dim=-1)
                topk_weights = F.softmax(topk_weights, dim=-1, dtype=torch.float32)
            else:
                topk_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
                topk_weights, topk_ids = torch.topk(topk_weights, layer.top_k, dim=-1)
                topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(x.dtype)

        # The HPU mixture_of_experts kernel compiles for bf16 (x.dtype) router
        # weights and int64 routing tables. The grouped-topk / custom-routing
        # helper returns float32 weights and int32 ids; the regular-topk path
        # above already normalized them, but the grouped path previously left
        # them unconverted -> the bf16 MoE kernel graph received a float32
        # router_weights tensor and failed to compile (synStatus 26). Normalize
        # for every routing path so the kernel inputs are dtype-consistent.
        topk_ids = topk_ids.to(torch.int64)
        topk_weights = topk_weights.to(x.dtype)

        if layer.moe_config.dp_size > 1:
            dp_metadata = get_hpu_dp_metadata()
            if not (self.has_moe_quant_config and self.use_dispatch_fn):
                hidden_states_across_dp = dp_metadata.hidden_states_across_dp if dp_metadata is not None else None
                x = dispatch_tensor(x, hidden_states_across_dp, layer.moe_config.is_sequence_parallel)

            topk_ids_across_dp = dp_metadata.topk_ids_across_dp if dp_metadata is not None else None
            topk_ids = dispatch_tensor(topk_ids, topk_ids_across_dp, layer.moe_config.is_sequence_parallel)

            topk_weights_across_dp = dp_metadata.topk_weights_across_dp if dp_metadata is not None else None
            topk_weights = dispatch_tensor(topk_weights, topk_weights_across_dp, layer.moe_config.is_sequence_parallel)
        elif layer.moe_config.is_sequence_parallel:
            # Sequence-parallel MoE without data parallelism (TP>1 + EP with the
            # allgather_reducescatter backend => use_sequence_parallel_moe). The
            # model block chunks tokens by tp_size before the experts and
            # all-gathers afterwards, expecting `self.experts` to be
            # token-neutral. Upstream MoERunner._maybe_combine (mirrored in
            # patched_fused_moe_forward) reduce-scatters the expert output over
            # the EP group whenever is_sequence_parallel is set, regardless of
            # dp_size. The paired dispatch all-gather is set up via dispatch_fn
            # only for dp_size > 1, so at dp_size == 1 the combine is unpaired
            # and halves the token count -> the block's final reshape fails.
            # All-gather x / topk over the EP group here to restore the
            # dispatch/combine symmetry (dp_metadata is None at dp_size == 1, so
            # dispatch_tensor allocates its own EP-sized output).
            x = dispatch_tensor(x, None, is_sequence_parallel=True)
            topk_ids = dispatch_tensor(topk_ids, None, is_sequence_parallel=True)
            topk_weights = dispatch_tensor(topk_weights, None, is_sequence_parallel=True)

        topk_ids = topk_ids.view(-1, topk_ids.shape[-1])
        topk_weights = topk_weights.view(-1, topk_weights.shape[-1])

        activation = _normalize_moe_activation(layer.activation)
        if activation == _SWIGLU_OAI_ACTIVATION:
            # Habana fused MoE lacks SwiGLU-OAI; compute the experts unfused
            # (dense), or gather-only routed experts at low-conc decode.
            output = _swigluoai_moe(
                layer,
                x,
                topk_ids,
                topk_weights,
                alpha=self.swiglu_alpha,
                beta=self.swiglu_beta,
                limit=self.swiglu_limit,
            )
        else:
            output = layer.moe_op(
                x,
                topk_ids,
                topk_weights,
                permuted_weights=True,
                activation=activation,
            )
        if layer.moe_config.dp_size > 1 or layer.moe_config.is_sequence_parallel:
            return output.view(*(output.size(0), *input_shape[1:]))
        else:
            return output.view(*input_shape)

    def forward_oot(
        self,
        layer: FusedMoE,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs,
    ):
        input_shape = x.shape
        x = x.view(-1, x.shape[-1])
        if not is_plain_softmax_topk(layer):
            topk_weights, topk_ids = select_experts_from_routed(layer, x, router_logits)
        else:
            import torch.nn.functional as F

            if self.model_type is not None and self.model_type in ["gpt_oss"]:
                topk_weights, topk_ids = torch.topk(router_logits, layer.top_k, dim=-1)
                topk_weights = F.softmax(topk_weights, dim=-1, dtype=torch.float32)
            else:
                topk_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
                topk_weights, topk_ids = torch.topk(topk_weights, layer.top_k, dim=-1)
                topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(x.dtype)

        # See apply_monolithic: the bf16 HPU MoE kernel needs int64 routing
        # tables and x.dtype router weights. Normalize for every routing path
        # (grouped-topk / custom routing returns int32 + float32) so the kernel
        # graph receives dtype-consistent inputs and compiles.
        topk_ids = topk_ids.to(torch.int64)
        topk_weights = topk_weights.to(x.dtype)

        if layer.moe_config.dp_size > 1:
            dp_metadata = get_hpu_dp_metadata()
            if not (self.has_moe_quant_config and self.use_dispatch_fn):
                hidden_states_across_dp = dp_metadata.hidden_states_across_dp if dp_metadata is not None else None
                x = dispatch_tensor(x, hidden_states_across_dp, layer.moe_config.is_sequence_parallel)

            topk_ids_across_dp = dp_metadata.topk_ids_across_dp if dp_metadata is not None else None
            topk_ids = dispatch_tensor(topk_ids, topk_ids_across_dp, layer.moe_config.is_sequence_parallel)

            topk_weights_across_dp = dp_metadata.topk_weights_across_dp if dp_metadata is not None else None
            topk_weights = dispatch_tensor(topk_weights, topk_weights_across_dp, layer.moe_config.is_sequence_parallel)
        elif layer.moe_config.is_sequence_parallel:
            # See apply_monolithic: at dp_size == 1 with sequence-parallel MoE
            # (TP>1 + EP), MoERunner._maybe_combine reduce-scatters the expert
            # output over the EP group but no paired dispatch all-gather runs
            # (dispatch_fn is wired only for dp_size > 1). Restore symmetry by
            # all-gathering the inputs over the EP group so the combine leaves
            # the token count unchanged for the block's post-experts reshape.
            x = dispatch_tensor(x, None, is_sequence_parallel=True)
            topk_ids = dispatch_tensor(topk_ids, None, is_sequence_parallel=True)
            topk_weights = dispatch_tensor(topk_weights, None, is_sequence_parallel=True)

        topk_ids = topk_ids.view(-1, topk_ids.shape[-1])
        topk_weights = topk_weights.view(-1, topk_weights.shape[-1])

        if self.model_type in ["gpt_oss"]:
            gpt_oss_out = layer.moe_op(
                x,
                topk_ids.to(torch.int64),
                topk_weights.to(x.dtype),
                permuted_weights=True,
                activation=_normalize_moe_activation(layer.activation),
            )
            if layer.moe_config.dp_size > 1 or layer.moe_config.is_sequence_parallel:
                return gpt_oss_out.view(*(gpt_oss_out.size(0), *input_shape[1:]))
            return gpt_oss_out.view(*input_shape)

        activation = _normalize_moe_activation(layer.activation)
        if activation == _SWIGLU_OAI_ACTIVATION:
            # Habana fused MoE lacks SwiGLU-OAI; compute the experts unfused
            # (dense), or gather-only routed experts at low-conc decode.
            output = _swigluoai_moe(
                layer,
                x,
                topk_ids,
                topk_weights,
                alpha=self.swiglu_alpha,
                beta=self.swiglu_beta,
                limit=self.swiglu_limit,
            )
        else:
            output = layer.moe_op(
                x,
                topk_ids,
                topk_weights,
                permuted_weights=True,
                activation=activation,
            )
        if layer.moe_config.dp_size > 1 or layer.moe_config.is_sequence_parallel:
            return output.view(*(output.size(0), *input_shape[1:]))
        else:
            return output.view(*input_shape)


def _launch_shared_experts_overlap(runner: MoERunnerBase, shared_experts_input: torch.Tensor | None) -> bool:
    """Start the shared-expert multi-stream overlap, tolerating either upstream API.

    Upstream keeps flip-flopping on how the aux-stream launch is spelled: vllm#51838
    added ``SharedExperts.maybe_forward_async`` plus a ``shared_experts_overlapping``
    kwarg on ``MoERunner._apply_quant_method``, vllm#52024 reverted to
    ``MoERunner._maybe_sync_shared_experts_stream``, and vllm#52033 re-landed the
    #51838 shape. Feature-detect so the next flip does not break the HPU fast path.

    On Gaudi every shape is a no-op — upstream gates the multi-stream path on
    ``current_platform.is_cuda_alike()`` — so falling through to "no overlap" on an
    unrecognised future shape stays functionally correct.

    Args:
        runner: The upstream ``MoERunner`` (``self`` of the patched forward).
        shared_experts_input: Shared-expert input, or None when there are none.

    Returns:
        True iff the launch was asynchronous, meaning the caller must pass
        ``shared_experts_overlapping=True`` down to ``_apply_quant_method``.
    """
    sync_stream = getattr(runner, "_maybe_sync_shared_experts_stream", None)
    if sync_stream is not None:
        # vllm#52024 shape: runner-side sync, overlap decided internally.
        sync_stream(shared_experts_input)
        return False

    shared_experts = getattr(runner, "_shared_experts", None)
    if shared_experts is None or shared_experts_input is None:
        return False

    # vllm#51838 / vllm#52033 shape: launch on the aux stream, await it later.
    forward_async = getattr(shared_experts, "maybe_forward_async", None)
    if forward_async is None:
        return False
    return bool(forward_async(shared_experts_input))


def _hpu_apply_moe_dp1(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    shared_experts_input: torch.Tensor | None,
    input_ids: torch.Tensor | None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """dp_size==1 fast path shared by the patched MoERunner forwards.

    Applies the gate and the routed/shared experts inline instead of going through the opaque
    ``torch.ops.vllm.moe_forward_shared`` custom op (``_forward_entry``), so that
    ``torch.ops.hpu.mixture_of_experts`` is traced into the compiled graph.
    """
    # Bypass _forward_impl entirely for dp_size==1 to eliminate
    # graph breaks from _sequence_parallel_context() (which calls
    # get_forward_context()), skip the no-op _maybe_dispatch(), and
    # avoid double gate / stream-sync calls that _forward_impl
    # would redundantly repeat.
    if self.moe_config.pcp_size > 1:
        raise RuntimeError("dp_size==1 fast path does not support pcp_size > 1")
    # Mirror MoERunner._forward_impl's pre-dispatch setup: the quant config
    # is initialized on routed_experts (which the runner holds directly), so
    # unlike the old FusedMoE-layer-based init we do NOT need the layer here.
    self.routed_experts._ensure_moe_quant_config_init()
    # Start the shared-expert aux stream before routed dispatch, mirroring
    # upstream MoERunner._forward_impl. Version-tolerant: see
    # _launch_shared_experts_overlap.
    shared_experts_overlapping = _launch_shared_experts_overlap(self, shared_experts_input)
    # Apply the gate if the runner holds it (mirrors _forward_impl).
    if self.gate is not None:
        if self._fse_fuse_gate:
            self._maybe_fuse_gate_weights()
            router_logits = torch.nn.functional.linear(hidden_states, self._combined_gate_weight)
        else:
            router_logits, _ = self.gate(hidden_states)
    # Core MoERunner._apply_quant_method takes no layer argument — it reads
    # everything it needs off the runner (self.routed_experts / self.router).
    # Call it exactly as upstream _forward_impl does. Only pass
    # shared_experts_overlapping when an async launch actually happened: that
    # is the only case in which the kwarg is guaranteed to exist upstream.
    extra_quant_kwargs = {"shared_experts_overlapping": True} if shared_experts_overlapping else {}
    shared_output, fused_hidden = self._apply_quant_method(
        hidden_states=hidden_states,
        router_logits=router_logits,
        shared_experts_input=shared_experts_input,
        input_ids=input_ids,
        **extra_quant_kwargs,
    )
    result = self._maybe_combine(shared_output, fused_hidden)
    return result


def patched_fused_moe_forward(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    shared_experts_input: torch.Tensor | None = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Patched forward that avoids graph breaks from ForwardContext lookups
    and dynamo per-layer string guards.

    Instead of calling _forward_impl (which uses _sequence_parallel_context
    and _maybe_dispatch — both of which access ForwardContext and cause
    torch.compile graph breaks), for dp_size==1 we inline the quant-config
    init, gate application, _apply_quant_method and _maybe_combine directly.
    This also bypasses self.layer_name (a per-layer string) so dynamo no
    longer emits per-layer string guards that trigger recompilation.

    After upstream PR #41184 (FusedMoE/MoERunner inversion), `self` IS the
    MoERunner: the expert weights and quant_method live on
    self.routed_experts, quant init moved to
    routed_experts._ensure_moe_quant_config_init(), and _apply_quant_method
    no longer takes a `layer` argument. The post-forward reduction sequence
    mirrors upstream MoERunner.forward so we stay in sync with the shared/
    fused output combination logic.

    The signature must match upstream ``MoERunner.forward`` (the Kimi-K3 latent runner passes all four
    arguments positionally). A caller that pre-applies the routed input transform passes the transformed
    routed input as ``hidden_states`` and the original hidden states as ``shared_experts_input``, so the
    transform is skipped then.
    """
    if shared_experts_input is None:
        hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)
    # Upstream _maybe_pad_hidden_states returns a 3-tuple: the (possibly padded)
    # hidden_states plus separate pre-transform and post-transform truncation
    # sizes (either may be None). Mirror MoERunner.forward, which keeps them
    # distinct — pre_xform strips fused_output before the routed-output
    # transform, post_xform strips the final output after all-reduce.
    hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (self._maybe_pad_hidden_states(
        shared_experts_input, hidden_states))

    if self.moe_config.dp_size == 1:
        result = _hpu_apply_moe_dp1(self, hidden_states, router_logits, shared_experts_input, input_ids)
    else:
        # Upstream PR #41184 dropped MoERunner._trtllm_mxfp4_unpadded_dim(); the
        # TRT-LLM MXFP4 unpadded hidden dim now comes from moe_config and is only
        # non-zero when the quant method produces unpadded output. Mirror
        # MoERunner.forward exactly so we stay in sync with the custom-op signature.
        hidden_dim_unpadded = (self.moe_config.hidden_dim_unpadded if self._quant_method.has_unpadded_output else 0)
        result = self._forward_entry(hidden_states, router_logits, shared_experts_input, input_ids,
                                     self._encode_layer_name(), hidden_dim_unpadded)

    # Mirror upstream MoERunner.forward post-_forward_entry pipeline.
    if isinstance(result, tuple):
        shared_output, fused_output = result
    else:
        shared_output, fused_output = None, result

    # Trim padding from fused_output before the routed-output transform, matching
    # upstream MoERunner.forward (latent MoE with shared experts).
    if og_hidden_dim_pre_xform is not None:
        fused_output = fused_output[..., :og_hidden_dim_pre_xform]

    # Mirror upstream MoERunner.forward's two mutually-exclusive all-reduce
    # points, threaded by _fused_output_is_reduced: reduce a latent routed
    # output before its (possibly non-linear) transform, then reduce shared
    # output to match, else all-reduce the combined sum in the final step.
    fused_output_is_reduced = self._fused_output_is_reduced
    fused_output, fused_output_is_reduced = self._maybe_reduce_routed_output_before_transform(
        fused_output, fused_output_is_reduced)

    shared_output = self._maybe_reduce_shared_expert_output(shared_output, fused_output_is_reduced)
    shared_output, fused_output = self._maybe_apply_routed_scale_to_output(shared_output, fused_output)
    fused_output = self.apply_routed_output_transform(fused_output)

    combined = (shared_output + fused_output) if shared_output is not None else fused_output

    combined = self._maybe_reduce_final_output(combined, og_hidden_dim_post_xform, fused_output_is_reduced)
    return self._maybe_add_zero_expert_output(combined)


def patched_latent_moe_fused_forward(
    self,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None,
    shared_experts_input: torch.Tensor | None,
) -> torch.Tensor:
    """HPU ``_fused_forward`` of the Kimi-K3 latent-MoE runner without the opaque custom op.

    Upstream ``ROCmLatentMoERunner._fused_forward`` calls ``self._forward_entry``
    (``torch.ops.vllm.moe_forward_shared``). The HPU compile backend cannot trace that op, so it falls
    back to eager for every MoE layer. For dp_size==1 this runs the same sequence as the patched
    ``MoERunnerBase.forward`` (``_hpu_apply_moe_dp1``) and keeps the runner's sharded up-projection tail.
    """
    if shared_experts_input is None:
        hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)

    hidden_states, og_hidden_dim_pre_xform, og_hidden_dim_post_xform = (self._maybe_pad_hidden_states(
        shared_experts_input, hidden_states))

    result = _hpu_apply_moe_dp1(self, hidden_states, router_logits, shared_experts_input, input_ids)
    shared_output, fused_output = result if isinstance(result, tuple) else (None, result)
    if shared_output is None:
        # The sharded up-projection tail accumulates into the shared-expert output, so it cannot run without it.
        raise RuntimeError("Kimi-K3 latent MoE tail requires the shared-expert output, but the MoE returned none")

    if og_hidden_dim_pre_xform is not None:
        fused_output = fused_output[..., :og_hidden_dim_pre_xform]

    result = self._shard_up_proj_tail(fused_output, shared_output, og_hidden_dim_post_xform)
    return self._maybe_add_zero_expert_output(result)


def _make_inline_forward_entry(runner):
    """Build a ``_forward_entry`` replacement that runs the MoE inline instead of the opaque custom op."""

    def _inline_forward_entry(hidden_states, router_logits, shared_experts_input, input_ids, *_args, **_kwargs):
        # layer_name and hidden_dim_unpadded (and any future extra arguments) are not needed by the inline path.
        return _hpu_apply_moe_dp1(runner, hidden_states, router_logits, shared_experts_input, input_ids)

    return _inline_forward_entry


def install_inline_moe_forward_entry(model: torch.nn.Module) -> int:
    """Replace ``_forward_entry`` (``torch.ops.vllm.moe_forward[_shared]``) of every MoE runner of ``model``.

    The HPU compile backend cannot trace these opaque custom ops and runs them eagerly ("Fallback required"),
    which breaks the graph at every MoE layer. Doing it on the instances covers every call site of the entry
    (``MoERunner.forward`` as well as runner subclasses such as the Kimi-K3 latent runner) in the process that
    owns the model. Only dp_size==1 / pcp_size==1 runners are replaced. Returns the number of runners changed.
    """
    if not _MOE_COMPILE:
        return 0
    replaced = 0
    class_names: set[str] = set()
    for module in model.modules():
        if not isinstance(module, MoERunnerBase):
            continue
        moe_config = module.moe_config
        if moe_config.dp_size != 1 or getattr(moe_config, "pcp_size", 1) > 1:
            continue
        module._forward_entry = _make_inline_forward_entry(module)
        class_names.add(type(module).__name__)
        replaced += 1
    if replaced:
        logger.debug("Replaced the opaque moe_forward entry with the inline HPU path in %d MoE runners (%s), pid %d",
                     replaced, ", ".join(sorted(class_names)), os.getpid())
    else:
        logger.warning("No MoE runner was switched to the inline HPU path (HPU_FUSED_MOE=%s), pid %d",
                       int(_MOE_COMPILE), os.getpid())
    return replaced


def prime_moe_runners_for_compile(model: torch.nn.Module) -> int:
    """Run the one-time first-forward work of the MoE runners of ``model`` before it is compiled.

    The first traced call of a decoder layer must see the steady state. Otherwise Dynamo breaks the graph at the
    one-time branch (the lazy ``moe_quant_config`` init of ``_hpu_apply_moe_dp1``, the ``info_once`` of the Kimi-K3
    latent runner's ``_shard_up_proj_tail``) and keeps the layer split into nested frames at that call stack
    even after the branch is no longer taken: one extra cache lookup and graph launch per frame and layer.
    Call after the weights are processed. Returns the number of runners primed.
    """
    primed = 0
    logged_tail = False
    for module in model.modules():
        if not isinstance(module, MoERunnerBase):
            continue
        routed_experts = getattr(module, "routed_experts", None)
        if routed_experts is not None and hasattr(routed_experts, "_ensure_moe_quant_config_init"):
            routed_experts._ensure_moe_quant_config_init()
        if getattr(module, "_logged_sharded_tail", True) is False:
            module._logged_sharded_tail = True
            logged_tail = True
        primed += 1
    if logged_tail:
        logger.debug("Kimi-K3 latent-MoE tail: up-projecting only this rank's hidden shard into the shared output.")
    logger.debug("Primed %d MoE runners for torch.compile, pid %d", primed, os.getpid())
    return primed


def get_compressed_expert_map(expert_map: torch.Tensor) -> str:
    """
    Compresses the expert map by removing any -1 entries.

    This implementation uses a standard Python loop, which is compatible with
    graph compilation modes that do not support dynamic shapes resulting from
    operations like `torch.where`.

    Args:
        expert_map (torch.Tensor): A tensor of shape (global_num_experts,)
            mapping a global expert index to its local index. Contains -1 for
            experts that are not assigned to the current rank.

    Returns:
        str: A string mapping from local to global index,
        ordered by global index.
            (e.g., "0->5, 1->12, 2->23")
    """
    mappings = []
    # A standard loop over a tensor with a known shape is statically analyzable.
    # `enumerate` provides the global_index (the position in the tensor) and
    # `local_index_tensor` (the value at that position).
    for global_index, local_index_tensor in enumerate(expert_map):
        local_index = local_index_tensor.item()
        # We only build strings for valid experts (those not marked as -1).
        if local_index != -1:
            mappings.append(f"{local_index}->{global_index}")

    return ", ".join(mappings)


def create_fused_moe_router(
    # common parameters
    top_k: int,
    global_num_experts: int,
    renormalize: bool = True,
    indices_type_getter: Callable[[], torch.dtype | None] | None = None,
    # grouped topk parameters
    use_grouped_topk: bool = False,
    num_expert_group: int | None = None,
    topk_group: int | None = None,
    scoring_func: str = "softmax",
    num_fused_shared_experts: int = 0,
    shared_expert_weight: float = 1.0,
    has_shared_expert_gate: bool = False,
    # grouped topk + fused topk bias parameters
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
    # custom routing parameters
    custom_routing_function: Callable | None = None,
    # eplb parameters
    eplb_state: EplbLayerState | None = None,
    # zero expert parameters
    zero_expert_type: str | None = None,
    num_logical_experts: int | None = None,
    hash_indices_table: torch.Tensor | None = None,
    # Deepseek V4 vision routing bias parameters
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
    # sequence-parallel padding parameters (upstream vLLM PR 56079+)
    skip_padding: bool = False,
) -> FusedMoERouter:
    """
    Factory function to create the appropriate FusedMoERouter subclass based on
    the provided parameters.

    The selection logic follows this priority order:
    1. RoutingSimulatorRouter - if VLLM_MOE_ROUTING_SIMULATION_STRATEGY env var is set
    2. ZeroExpertRouter - if zero_expert_type is not None
    3. GroupedTopKRouter - if use_grouped_topk is True
    4. CustomRoutingRouter - if custom_routing_function is not None
    5. FusedTopKBiasRouter - if e_score_correction_bias is not None
    6. FusedTopKRouter - default fallback

    Common arguments:
        top_k: Number of experts to select per token
        global_num_experts: Total number of experts in the model
        renormalize: Whether to renormalize the routing weights

    Grouped topk arguments:
        use_grouped_topk: Whether to use grouped top-k routing
        num_expert_group: Number of expert groups (for grouped routing)
        topk_group: Top-k within each group (for grouped routing)
        scoring_func: Scoring function to use ("softmax" or "sigmoid")
        num_fused_shared_experts: Number of fused shared experts (for ROCm AITER)
        shared_expert_weight: Weight of the fused shared-expert slot (upstream
            vLLM d039c171+). Accepted for signature parity; unused on HPU since
            the fused-shared-expert path is not taken (default 1.0 no-op).
        has_shared_expert_gate: Whether the last fused shared-expert columns of
            the router logits are gate logits (upstream vLLM PR 64737). Accepted
            for signature parity; only the ROCm AITER shared-expert router reads
            it, and HPU does not build that router.

    Grouped topk and fused topk bias arguments:
        routed_scaling_factor: Scaling factor for routed weights
        e_score_correction_bias: Optional bias correction for expert scores

    Custom routing arguments:
        custom_routing_function: Optional custom routing function

    EPLB arguments:
        eplb_state: EPLB (Expert Parallelism Load Balancing) state

    Zero expert arguments:
        zero_expert_type: Type of zero expert (e.g. identity). If not None,
            creates a ZeroExpertRouter.
        num_logical_experts: Number of real (non-zero) experts. Required when
            zero_expert_type is not None.

    Hash Indices Table:
        hash_indices_table: Used to map input_ids to experts, needed for
            Deepseek V4

    Sequence-parallel padding arguments (upstream vLLM PR 56079+):
        skip_padding: Whether grouped routing should invalidate padding rows.
            Forwarded to GroupedTopKRouter for signature parity; the guard it
            enables (VLLM_MOE_SKIP_PADDING + a DeepEP-v2-kernel forward
            context) is not exercised on HPU, so this is a no-op here.

    Vision routing bias arguments (upstream vLLM PR 54566+):
        bias_vl: Vision routing bias for image tokens (Deepseek V4).
        image_sentinel_lo: First of five consecutive in-vocab image sentinel
            ids (0 = vision routing disabled). Both are forwarded to
            FusedTopKBiasRouter, which owns the vision-bias routing path.

    Returns:
        An instance of the appropriate FusedMoERouter subclass
    """

    routing_strategy = envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
    if routing_strategy != "":
        return RoutingSimulatorRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )

    if zero_expert_type is not None:
        assert num_logical_experts is not None, "num_logical_experts is required when zero_expert_type is set"
        assert e_score_correction_bias is not None, "e_score_correction_bias is required when zero_expert_type is set"
        return ZeroExpertRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
            e_score_correction_bias=e_score_correction_bias,
            num_logical_experts=num_logical_experts,
            zero_expert_type=zero_expert_type,
            scoring_func=scoring_func,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )

    if use_grouped_topk:
        assert custom_routing_function is None
        if num_expert_group is None or topk_group is None:
            raise ValueError("num_expert_group and topk_group must be provided when use_grouped_topk is True")
        if current_config_is_kimi_k3():
            enable_kimi_k3_grouped_topk()
        grouped_topk_router = GroupedTopKRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            renormalize=renormalize,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            e_score_correction_bias=e_score_correction_bias,
            num_fused_shared_experts=num_fused_shared_experts,
            skip_padding=skip_padding,
        )
        return grouped_topk_router

    if custom_routing_function is not None:
        return CustomRoutingRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
            custom_routing_function=custom_routing_function,
            renormalize=renormalize,
        )

    assert scoring_func in ["sigmoid", "softmax", "sqrtsoftplus"]

    if e_score_correction_bias is not None or hash_indices_table is not None:
        return FusedTopKBiasRouter(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
            e_score_correction_bias=e_score_correction_bias,
            scoring_func=scoring_func,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            hash_indices_table=hash_indices_table,
            num_fused_shared_experts=num_fused_shared_experts,
            shared_expert_weight=shared_expert_weight,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
        )

    return FusedTopKRouter(
        top_k=top_k,
        global_num_experts=global_num_experts,
        eplb_state=eplb_state,
        renormalize=renormalize,
        scoring_func=scoring_func,
    )


# Apply patches
_orig_default_moe_runner_forward = MoERunnerBase.forward

# When enabled, bypasses the opaque torch.ops.vllm.moe_forward_shared custom
# op wrapper so that torch.ops.hpu.mixture_of_experts is captured directly in
# compiled Synapse graphs instead of running eagerly.
# Set HPU_FUSED_MOE=0 to disable and fall back to the original path.
_MOE_COMPILE = os.getenv("HPU_FUSED_MOE", "1") == "1"


def _patched_default_moe_runner_forward(self, *args, **kwargs):
    if _MOE_COMPILE:
        return patched_fused_moe_forward(self, *args, **kwargs)
    return _orig_default_moe_runner_forward(self, *args, **kwargs)


MoERunnerBase.forward = _patched_default_moe_runner_forward

# Note: after upstream PR #41184, FusedMoE is a factory function (not an
# nn.Module subclass), so there is no FusedMoE.__init__ to patch. The
# dp_size==1 fast path in patched_fused_moe_forward operates directly on the
# MoERunner (self.routed_experts / self.gate), so no stashed layer reference
# is required.

vllm.model_executor.layers.fused_moe.layer.get_compressed_expert_map = get_compressed_expert_map
vllm.model_executor.layers.fused_moe.router.router_factory.create_fused_moe_router = create_fused_moe_router
vllm.model_executor.layers.fused_moe.layer.create_fused_moe_router = create_fused_moe_router

# Enable non-gated (is_act_and_mul=False) MoE on HPU.
#
# vLLM's FusedMoEConfig.__post_init__ ends with a guard that raises
# NotImplementedError for non-gated activations on any platform that is not
# CUDA/XPU/ROCm -- that guard lives in vLLM Python core and has no HPU branch,
# so it fires even though the Habana fused-MoE kernel now handles non-gated
# experts directly. Relax it: run the original __post_init__ and swallow only
# that guard. We identify the guard by CONFIG STATE (a non-gated activation),
# not by the exception message -- the message is prose upstream can reword at
# will, whereas ``is_act_and_mul`` is a stable public property. The guard is the
# final statement of __post_init__, so all other configuration has already
# completed by the time it fires -- swallowing it leaves a fully-initialized
# config. Drop this once vLLM core adds HPU to the supported-platform list.
from vllm.model_executor.layers.fused_moe import config as _vllm_moe_config  # noqa: E402

_orig_moe_config_post_init = _vllm_moe_config.FusedMoEConfig.__post_init__


def _patched_moe_config_post_init(self):
    try:
        _orig_moe_config_post_init(self)
    except NotImplementedError:
        # Swallow ONLY vLLM core's non-gated-activation platform guard, which on
        # HPU (is_cuda_alike()/is_xpu() both False) fires for every non-gated
        # activation. Identify it by config state, not the exception message: a
        # non-gated config (is_act_and_mul False) is the exact and only case the
        # guard targets. Any NotImplementedError from a gated config is unrelated
        # -- re-raise it untouched.
        if self.is_act_and_mul:
            raise


_vllm_moe_config.FusedMoEConfig.__post_init__ = _patched_moe_config_post_init
