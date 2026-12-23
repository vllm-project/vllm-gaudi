import torch
from itertools import islice

from vllm.distributed import get_pp_group, tensor_model_parallel_all_gather
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.deepseek_v2 import (DeepseekV32IndexerCache, Indexer)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.sequence import IntermediateTensors

from vllm_gaudi.models.utils import sequence_parallel_chunk


def _get_hpu_llama_4_scaling(original_max_position_embeddings: int, scaling_beta: float,
                             positions: torch.Tensor) -> torch.Tensor:
    scaling = 1 + scaling_beta * torch.log(1 + torch.floor(positions / original_max_position_embeddings))
    # Broadcast over num_heads and head_dim
    scaling = scaling[..., None, None]

    # Squeeze dimension of scaling factor to match expected shape on HPU
    return scaling.reshape(-1, *scaling.shape[-2:])


deepseek_v2._get_llama_4_scaling = _get_hpu_llama_4_scaling
# Upstream's opaque chunk op has no HPU lowering (see vllm_gaudi/models/utils.py).
deepseek_v2.sequence_parallel_chunk = sequence_parallel_chunk


def _all_gather_tokens(hidden_states: torch.Tensor, residual: torch.Tensor,
                       num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the TP chunks of a sequence-parallel layer back into full-token hidden states and residual."""
    combined_states = torch.cat([hidden_states, residual], dim=-1)
    combined_states = tensor_model_parallel_all_gather(combined_states, 0)
    combined_states = combined_states[:num_tokens]
    hidden_size = hidden_states.shape[-1]
    hidden_states, residual = combined_states.split([hidden_size, hidden_size], dim=-1)
    return hidden_states, residual


def _hpu_deepseek_v2_model_forward(
    self,
    input_ids: torch.Tensor | None,
    positions: torch.Tensor,
    intermediate_tensors: IntermediateTensors | None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor | IntermediateTensors:
    """HPU DeepseekV2Model.forward.

    Upstream all-gathers the hidden states whenever ``hidden_states.shape[0] != positions.shape[0]``, assuming flat
    ``[num_tokens, hidden]`` states and 1D positions. On HPU ``positions`` is 2D ``[bs, seq]`` while
    ``DeepseekV2MoE.forward`` returns ``[bs*seq, H]``, so that check fires for any prompt. Without sequence-parallel
    MoE no layer chunks tokens and the all-gathers are skipped. With it, the states and positions are flattened to
    tokens (positions as ``[num_tokens, 1]``, which the HPU rotary embedding accepts), so the upstream decoder layers
    see the shapes they expect, and the all-gathers below follow an explicit flag rather than the shapes: the chunk of
    a 1-token step has one row per TP rank (sequence_parallel_chunk pads), so its shape matches the full states.
    """
    if get_pp_group().is_first_rank:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided "
                                 "to DeepseekV2Model.forward")
            hidden_states = self.embed_input_ids(input_ids)
        residual = None
    else:
        assert intermediate_tensors is not None
        hidden_states = intermediate_tensors["hidden_states"]
        residual = intermediate_tensors["residual"]

    # Compute llama 4 scaling once per forward pass if enabled
    llama_4_scaling_config = getattr(self.config, "llama_4_scaling", None)
    llama_4_scaling: torch.Tensor | None
    if llama_4_scaling_config is not None:
        llama_4_scaling = deepseek_v2._get_llama_4_scaling(
            original_max_position_embeddings=llama_4_scaling_config["original_max_position_embeddings"],
            scaling_beta=llama_4_scaling_config["beta"],
            positions=positions,
        )
    else:
        llama_4_scaling = None

    sequence_parallel = _stage_uses_sequence_parallel_moe(self)
    num_tokens = positions.numel()
    if sequence_parallel:
        positions = positions.reshape(num_tokens, 1)
        hidden_states = hidden_states.reshape(num_tokens, -1)
        if residual is not None:
            residual = residual.reshape(num_tokens, -1)
    # Whether hidden_states and residual hold this TP rank's chunk of the tokens (output of a sequence-parallel layer).
    chunked = False

    aux_hidden_states = []
    for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
    ):
        # A dense layer needs the whole states. A sequence-parallel layer gathers a chunked input itself, but tells
        # it by its shape, which a 1-token step does not show: gather that one here.
        if chunked and (not layer.use_sequence_parallel_moe or hidden_states.shape[0] == num_tokens):
            hidden_states, residual = _all_gather_tokens(hidden_states, residual, num_tokens)
            chunked = False
        if idx in self.aux_hidden_state_layers:
            # residual is None before the first layer runs (first PP rank);
            # treat it as zero so the pre-residual hidden state is just
            # hidden_states.
            aux_hidden_state = hidden_states if residual is None else hidden_states + residual
            if chunked:
                aux_hidden_state = tensor_model_parallel_all_gather(aux_hidden_state, 0)[:num_tokens]
            aux_hidden_states.append(aux_hidden_state)
        hidden_states, residual = layer(positions, hidden_states, residual, llama_4_scaling)
        chunked = sequence_parallel and layer.use_sequence_parallel_moe

    if not get_pp_group().is_last_rank:
        if chunked:
            # PP transport expects full-token tensors replicated across TP ranks.
            hidden_states, residual = _all_gather_tokens(hidden_states, residual, num_tokens)
        return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})

    if chunked:
        hidden_states, residual = _all_gather_tokens(hidden_states, residual, num_tokens)

    # The id after the last layer selects its output, as in EagleModelMixin._maybe_add_hidden_state.
    if self.end_layer in self.aux_hidden_state_layers:
        aux_hidden_states.append(hidden_states if residual is None else hidden_states + residual)

    hidden_states, _ = self.norm(hidden_states, residual)
    if len(aux_hidden_states) > 0:
        return hidden_states, aux_hidden_states
    return hidden_states


def _stage_uses_sequence_parallel_moe(model) -> bool:
    """Whether any layer of this pipeline stage runs sequence-parallel MoE.

    Decided once in DeepseekV2Model.__init__. Subclasses that build their model with nn.Module.__init__ instead
    (UnlimitedOCR2Model, EagleMistralLarge3Model) do not have the attribute: work it out from the layers then.
    """
    cached = getattr(model, "hpu_sequence_parallel_moe", None)
    if cached is not None:
        return cached
    return any(layer.use_sequence_parallel_moe for layer in islice(model.layers, model.start_layer, model.end_layer))


_orig_deepseek_v2_model_init = deepseek_v2.DeepseekV2Model.__init__


def _hpu_deepseek_v2_model_init(self, *args, **kwargs) -> None:
    _orig_deepseek_v2_model_init(self, *args, **kwargs)
    # Fixed for the model's lifetime.
    self.hpu_sequence_parallel_moe = _stage_uses_sequence_parallel_moe(self)


deepseek_v2.DeepseekV2Model.__init__ = _hpu_deepseek_v2_model_init
# Applies to DeepseekV2/V3/Deepseek/GlmMoe/DSA — all share model_cls = DeepseekV2Model.
deepseek_v2.DeepseekV2Model.forward = _hpu_deepseek_v2_model_forward

# ---------------------------------------------------------------------------
# DSA / Indexer enablement on HPU
# ---------------------------------------------------------------------------

# --- IndexerCache: BF16 storage instead of FP8 uint8 -----------------------
_orig_indexer_cache_init = DeepseekV32IndexerCache.__init__


def _hpu_indexer_cache_init(self, head_dim, dtype, prefix, cache_config):
    if dtype == torch.uint8:
        head_dim = head_dim * 128 // (128 + 4)
        dtype = torch.bfloat16
    _orig_indexer_cache_init(self, head_dim, dtype, prefix, cache_config)


DeepseekV32IndexerCache.__init__ = _hpu_indexer_cache_init


def _hpu_indexer_cache_get_attn_backend(self):
    from vllm_gaudi.attention.backends.hpu_attn import HPUMLAAttentionBackend
    return HPUMLAAttentionBackend


DeepseekV32IndexerCache.get_attn_backend = _hpu_indexer_cache_get_attn_backend


def _hpu_indexer_cache_bind_kv_cache(self, kv_cache) -> None:
    """Store the HPU per-layer indexer-cache tuple unchanged.

    Upstream ``DeepseekV32IndexerCache.bind_kv_cache`` does
    ``self.kv_cache = kv_cache.squeeze(1)``, assuming a single packed
    ``[B, H=1, N, C]`` tensor. On HPU the model runner allocates a per-layer
    ``(key_cache, value_cache, key_scales, value_scales)`` tuple for this cache
    group too (same as ``HPUMLAAttention``, see ``oot_mla.py``), so ``.squeeze``
    raises ``AttributeError: 'tuple' object has no attribute 'squeeze'``. Keep
    the tuple as-is for the HPU path.
    """
    self.kv_cache = kv_cache


DeepseekV32IndexerCache.bind_kv_cache = _hpu_indexer_cache_bind_kv_cache


# --- Indexer.forward: BF16 path, skip FP8 quantization ---------------------
def _hpu_indexer_forward(self, hidden_states, qr, positions, rotary_emb):
    q, _ = self.wq_b(qr)
    q = q.view(-1, self.n_head, self.head_dim)
    q_pe, q_nope = torch.split(q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
    kw, _ = self.wk_weights_proj(hidden_states)
    kw = kw.reshape(-1, kw.shape[-1])
    k, weights = torch.split(kw, [self.head_dim, self.n_head], dim=-1)
    k = self.k_norm(k.contiguous())
    k_pe, k_nope = torch.split(k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
    q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
    q_pe = q_pe.reshape(-1, self.n_head, self.rope_dim)
    k_pe = k_pe.reshape(-1, self.rope_dim)
    k_nope = k_nope.reshape(-1, self.head_dim - self.rope_dim)
    q = torch.cat([q_pe, q_nope], dim=-1)
    k = torch.cat([k_pe, k_nope], dim=-1)
    weights = weights.reshape(-1, self.n_head) * (self.softmax_scale * self.n_head_scale)
    return self.indexer_op(hidden_states, q, k, weights)


Indexer.forward = _hpu_indexer_forward


# --- SparseAttnIndexer: dispatch to HPU forward -----------------------------
def _hpu_sparse_indexer_forward_native(self, hidden_states, q_quant, k, weights):
    from vllm_gaudi.ops.hpu_sparse_attn_indexer import forward_hpu
    return forward_hpu(self, hidden_states, q_quant, k, weights)


SparseAttnIndexer.forward_native = _hpu_sparse_indexer_forward_native
