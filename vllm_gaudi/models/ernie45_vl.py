import torch
from vllm.model_executor.models.ernie45_vl import (
    Ernie4_5VLMultiModalProcessor,
    Ernie4_5_VLProcessingInfo,
    Ernie4_5_VLDummyInputsBuilder,
    Ernie4_5_VLMoeForConditionalGeneration,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm.model_executor.models.ernie45_vl_moe import (
    Ernie4_5_VLMoeDecoderLayer,
    Ernie4_5_VLMoeMoE,
    ModalityTokenIndices,
)
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.config import VllmConfig
from einops import rearrange
import types


@MULTIMODAL_REGISTRY.register_processor(
    Ernie4_5VLMultiModalProcessor,
    info=Ernie4_5_VLProcessingInfo,
    dummy_inputs=Ernie4_5_VLDummyInputsBuilder,
)
class HpuErnie4_5_VLMoeForConditionalGeneration(Ernie4_5_VLMoeForConditionalGeneration):

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Ernie4_5_VisionTransformer -> Ernie4_5_VisionBlock -> Ernie4_5_VisionAttention
        # modify Ernie4_5_VisionAttention's forward
        for vision_block in self.vision_model.blocks:
            vision_block.attn.forward = types.MethodType(ernie4_5_visionattention_forward_hpu, vision_block.attn)

        # Ernie4_5_VLMoeForCausalLM -> Ernie4_5_VLMoeModel -> Ernie4_5_VLMoeDecoderLayer -> Ernie4_5_VLMoeMoE
        # modify Ernie4_5_VLMoeMoE's forward
        for decode_layer in self.language_model.model.layers:
            if isinstance(decode_layer, Ernie4_5_VLMoeDecoderLayer) and isinstance(decode_layer.mlp, Ernie4_5_VLMoeMoE):
                decode_layer.mlp.forward = types.MethodType(ernie4_5_vlmoemoe_forward_hpu, decode_layer.mlp)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = super().embed_input_ids(input_ids, multimodal_embeddings, is_multimodal=is_multimodal)
        if self._is_patch is not None:
            # Upstream routing reads a flat CPU bool mask; the HPU runner passes mrope models an index tensor.
            self._is_patch = _patch_mask_cpu(self._is_patch, input_ids.numel())
            self._mm_input_ids = input_ids.reshape(-1)
        return inputs_embeds


def _patch_mask_cpu(is_patch: torch.Tensor, num_tokens: int) -> torch.Tensor:
    """Return the patch tokens as a flat CPU bool mask.

    Args:
        is_patch: Bool mask or int index tensor of the patch tokens.
        num_tokens: Number of tokens in the flattened input.

    Returns:
        Bool tensor of shape ``[num_tokens]`` on the CPU.
    """
    if is_patch.dtype == torch.bool:
        return is_patch.reshape(-1).cpu()
    mask = torch.zeros(num_tokens, dtype=torch.bool)
    mask[is_patch.cpu()] = True
    return mask


def ernie4_5_vlmoemoe_forward_hpu(
    self,
    hidden_states: torch.Tensor,
    token_indices: ModalityTokenIndices | None,
    **kwargs: object,
) -> torch.Tensor:
    orig_shape = hidden_states.shape
    hidden_dim = hidden_states.shape[-1]
    hidden_states = hidden_states.view(-1, hidden_dim)

    if token_indices is not None and token_indices.text.numel() == 0:
        # only vision modal input
        router_logits, _ = self.vision_experts_gate(hidden_states.to(dtype=torch.float32))
        final_hidden_states = self.vision_experts(hidden_states=hidden_states, router_logits=router_logits)
    elif token_indices is not None:
        # Mixed input: run both expert sets on every token and blend by mask, keeping shapes static on HPU.
        # Patches go to the vision experts; of the boundary tokens, only the image/video delimiters do.
        visual_token_mask = torch.zeros((hidden_states.shape[0], 1), dtype=torch.bool, device=hidden_states.device)
        visual_token_mask.index_fill_(0, token_indices.vision[:token_indices.num_patches], True)
        visual_token_mask.index_copy_(0, token_indices.boundary, token_indices.boundary_is_vision)
        text_token_mask = ~visual_token_mask
        text_router_logits, _ = self.text_experts_gate(hidden_states.to(dtype=torch.float32))
        text_experts_output = self.text_experts(hidden_states=hidden_states, router_logits=text_router_logits)
        vision_router_logits, _ = self.vision_experts_gate(hidden_states.to(dtype=torch.float32))
        vision_experts_output = self.vision_experts(hidden_states=hidden_states, router_logits=vision_router_logits)
        final_hidden_states = (text_experts_output * text_token_mask + vision_experts_output * visual_token_mask)
    else:
        # only text modal input
        text_router_logits, _ = self.text_experts_gate(hidden_states.to(dtype=torch.float32))

        final_hidden_states = self.text_experts(hidden_states=hidden_states, router_logits=text_router_logits)

    return final_hidden_states.view(orig_shape)


def ernie4_5_visionattention_forward_hpu(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor,
        max_seqlen: torch.Tensor | None = None,  # Only used for Flash Attention
) -> torch.Tensor:
    # [s, b, c] --> [s, b, head * 3 * head_dim]
    x, _ = self.qkv(x)

    # [s, b, 3 * head * head_dim] -> 3 * [s, b, head, head_dim]
    q, k, v = self.split_qkv(x)

    q, k, v = (rearrange(x, "s b ... -> b s ...").contiguous() for x in (q, k, v))
    if rotary_pos_emb is not None:
        qk_concat = torch.cat([q, k], dim=0)
        qk_rotated = self.apply_rotary_emb(
            qk_concat,
            rotary_pos_emb.cos(),
            rotary_pos_emb.sin(),
        )
        q, k = torch.chunk(qk_rotated, 2, dim=0)

    output = self.attn(
        query=q,
        key=k,
        value=v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
    if len(output.shape) == 3:
        context_layer = rearrange(output, "b s ... -> s b ...").contiguous()
    else:
        context_layer = rearrange(output, "b s h d -> s b (h d)").contiguous()

    output, _ = self.proj(context_layer)
    return output
