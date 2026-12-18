# SPDX-License-Identifier: Apache-2.0

###############################################################################
# Copyright (C) 2024 Habana Labs, Ltd. an Intel Company
###############################################################################

from dataclasses import dataclass
from typing import Optional, Union
from vllm.v1.attention.backend import MultipleOf

import torch

from vllm.v1.attention.backend import AttentionMetadata, AttentionImpl
from vllm_gaudi.attention.backends.hpu_attn import (HPUAttentionBackend, HPUAttentionImpl, HPUAttentionMetadata)
from vllm_gaudi.extension.logger import logger as init_logger
from vllm_gaudi.extension.runtime import get_config
from vllm.v1.attention.backends.registry import (register_backend, AttentionBackendEnum)

logger = init_logger()


@register_backend(AttentionBackendEnum.CUSTOM, "HPU_ATTN_V1")
class HPUAttentionBackendV1(HPUAttentionBackend):

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["AttentionImpl"]:
        return HPUAttentionImpl

    @staticmethod
    def get_metadata_cls() -> type["AttentionMetadata"]:
        return HPUAttentionMetadataV1

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[Union[int, MultipleOf]]:
        # 16 is supported for testing/smaller models; 128 is the standard HPU
        # kernel block size; 528 is required for Granite 4.0-H
        # (granitemoehybrid) without prefix caching (16-token FA alignment),
        # 768 with prefix caching (chunk-aligned).
        # vLLM picks the largest listed size that divides the KV-manager block,
        # e.g. 528 for the 4224-token page of Nemotron-H on 4 cards. With such
        # large kernel blocks, exact copies from the context (long numbers,
        # UUIDs) go wrong more often, so models with prefer_128_kernel_blocks
        # keep 128 whenever it divides the block.
        if (kv_cache_spec is not None and kv_cache_spec.block_size % 128 == 0
                and get_config().prefer_128_kernel_blocks):
            return [128]
        return [16, 128, 528, 768]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        # Always prefer 128-token HPU kernel blocks. For Granite 4.0-H,
        # check_and_update_config computes the correct block size (528 or
        # 768) before update_block_size_for_backend runs.
        return 128


@dataclass
class HPUAttentionMetadataV1(HPUAttentionMetadata):
    # TODO(kwisniewski98): for now, in V1 input positions are not provided
    # which needs to be fixed in the future, as we need to support MLA
    """Metadata for HPUAttentionbackend."""
    is_prompt: bool
    attn_bias: Optional[torch.Tensor]
    seq_lens_tensor: Optional[torch.Tensor]
    context_lens_tensor: Optional[torch.Tensor]
    query_start_loc: Optional[torch.Tensor] = None
    query_start_loc_p: Optional[torch.Tensor] = None
    padding_mask_flat: Optional[torch.Tensor] = None
    blocks_caching_range: Optional[torch.Tensor] = None
    mamba_chunks_to_block_mapping: Optional[torch.Tensor] = None
    seqlens_offsets_for_blocks: Optional[torch.Tensor] = None
    # Mamba2 decode with speculative decoding (see HPUMambaMixer2): per cache
    # group, the slot holding the state after the previous step's last
    # accepted token [num_groups, batch], the slots receiving the state after
    # each query token [num_groups, batch, num_tokens], and the conv window
    # offset of the live history [batch]. None unless speculative decoding.
    mamba_spec_load_indices: Optional[torch.Tensor] = None
    mamba_spec_store_indices: Optional[torch.Tensor] = None
    mamba_spec_conv_offsets: Optional[torch.Tensor] = None
    window_block_list: Optional[torch.Tensor] = None
    # Multi sliding-group window storage (upstream's n:1 grouping splits the
    # sliding layers into several single-purpose groups; each group's block
    # table holds its own ids): the per-group window slot mappings and block
    # id lists, stacked with the group index on dim 0. The remaining window
    # fields (block groups/usage/mapping/attn bias and the mask frames) are
    # derived from per-request structure that is identical across sliding
    # groups, so they stay shared. None when there is at most one sliding
    # group -- the single-group fields above then carry everything.
    window_slot_mapping_by_group: Optional[torch.Tensor] = None
    window_block_list_by_group: Optional[torch.Tensor] = None
    image_seg_ids: Optional[torch.Tensor] = None
    indexer_block_index: Optional[torch.Tensor] = None

    def seq_len(self):
        return self.slot_mapping.size(-1)

    def num_blocks(self):
        if self.block_list is None:
            return 0
        return self.block_list.numel()

    @classmethod
    def make_prefill_metadata(cls,
                              attn_bias,
                              block_list,
                              context_lens_tensor,
                              seq_lens_tensor,
                              slot_mapping,
                              block_size,
                              prep_initial_states=None,
                              has_initial_states_p=None,
                              last_chunk_indices_p=None,
                              load_indices_tensor=None,
                              store_indices_tensor=None,
                              query_start_loc=None,
                              padding_mask_flat=None,
                              blocks_caching_range=None,
                              mamba_chunks_to_block_mapping=None,
                              seqlens_offsets_for_blocks=None,
                              window_block_list=None,
                              window_slot_mapping=None,
                              window_slot_mapping_by_group=None,
                              window_block_list_by_group=None,
                              image_seg_ids=None):
        return cls(is_prompt=True,
                   block_list=block_list,
                   block_mapping=None,
                   block_usage=None,
                   block_groups=None,
                   attn_bias=attn_bias,
                   alibi_blocks=None,
                   context_lens_tensor=context_lens_tensor,
                   seq_lens_tensor=seq_lens_tensor,
                   input_positions=None,
                   slot_mapping=slot_mapping,
                   block_size=block_size,
                   prep_initial_states=prep_initial_states,
                   has_initial_states_p=has_initial_states_p,
                   last_chunk_indices_p=last_chunk_indices_p,
                   load_indices_tensor=load_indices_tensor,
                   store_indices_tensor=store_indices_tensor,
                   query_start_loc=query_start_loc,
                   query_start_loc_p=query_start_loc,
                   padding_mask_flat=padding_mask_flat,
                   blocks_caching_range=blocks_caching_range,
                   mamba_chunks_to_block_mapping=mamba_chunks_to_block_mapping,
                   seqlens_offsets_for_blocks=seqlens_offsets_for_blocks,
                   window_block_list=window_block_list,
                   window_slot_mapping=window_slot_mapping,
                   window_slot_mapping_by_group=window_slot_mapping_by_group,
                   window_block_list_by_group=window_block_list_by_group,
                   image_seg_ids=image_seg_ids)

    @classmethod
    def make_decode_metadata(cls,
                             block_list,
                             block_usage,
                             block_groups,
                             input_positions,
                             slot_mapping,
                             block_size,
                             window_block_list,
                             window_block_usage,
                             window_block_groups,
                             window_slot_mapping,
                             chunked_block_list,
                             chunked_block_usage,
                             chunked_block_groups,
                             load_indices_tensor=None,
                             store_indices_tensor=None,
                             query_start_loc=None,
                             seq_lens_tensor=None,
                             indexer_block_index=None,
                             mamba_spec_load_indices=None,
                             mamba_spec_store_indices=None,
                             mamba_spec_conv_offsets=None,
                             window_slot_mapping_by_group=None,
                             window_block_list_by_group=None):
        return cls(is_prompt=False,
                   block_mapping=None,
                   alibi_blocks=None,
                   attn_bias=None,
                   seq_lens_tensor=seq_lens_tensor,
                   context_lens_tensor=None,
                   block_list=block_list,
                   block_usage=block_usage,
                   block_groups=block_groups,
                   window_block_list=window_block_list,
                   window_block_usage=window_block_usage,
                   window_block_groups=window_block_groups,
                   window_slot_mapping=window_slot_mapping,
                   window_slot_mapping_by_group=window_slot_mapping_by_group,
                   window_block_list_by_group=window_block_list_by_group,
                   chunked_block_list=chunked_block_list,
                   chunked_block_usage=chunked_block_usage,
                   chunked_block_groups=chunked_block_groups,
                   input_positions=input_positions,
                   slot_mapping=slot_mapping,
                   block_size=block_size,
                   prep_initial_states=None,
                   load_indices_tensor=load_indices_tensor,
                   store_indices_tensor=store_indices_tensor,
                   query_start_loc=query_start_loc,
                   query_start_loc_p=query_start_loc,
                   indexer_block_index=indexer_block_index,
                   mamba_spec_load_indices=mamba_spec_load_indices,
                   mamba_spec_store_indices=mamba_spec_store_indices,
                   mamba_spec_conv_offsets=mamba_spec_conv_offsets)
