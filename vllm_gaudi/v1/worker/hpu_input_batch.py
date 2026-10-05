# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Datastructures defining an input batch

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, cast

import numpy as np
import torch

from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams, SamplingType
from vllm_gaudi.v1._vendored._compat import swap_dict_values
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import LogprobsTensors
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates
from vllm_gaudi.v1._vendored.sample.metadata import SamplingMetadata
from vllm_gaudi.v1._vendored.worker.block_table import MultiGroupBlockTable
from vllm_gaudi.v1._vendored.sample.logits_processor import (BatchUpdateBuilder, LogitsProcessors, MoveDirectionality)
from vllm_gaudi.v1._vendored.sample.thinking_budget_state import maybe_create_thinking_budget_state_holder
from vllm_gaudi.v1.sample.hpu_logits_processors import logitsprocs_for_call
from vllm_gaudi.v1.sample.hpu_thinking_budget import budgeted_rows, sync_thinking_budget, thinking_budget_for_call

from vllm_gaudi.utils import async_h2d_copy, async_h2d_update

if TYPE_CHECKING:
    from vllm.config.reasoning import ReasoningConfig


def splice_placeholders(output_token_ids: list[int], new_ids: list[int], num_slots: Optional[int] = None) -> None:
    """Replace the newest -1 placeholders of ``output_token_ids`` in place with one step's sampled ids.

    Under async scheduling every step appends a -1 per request, and the real ids are only spliced in while a
    penalty or bad-words consumer needs them, so a request can also carry older placeholders, for tokens already in
    the KV cache. Those stay, so the list length keeps matching the tokens in the KV cache.

    With async speculative decoding the scheduler counts a placeholder for each of the step's tokens, its drafts
    included, as if all were accepted, and the runner mirrors that count. Then num_slots is the step's count for the
    request (1 + its drafts): its valid ids replace all of those newest placeholders, so the slots of rejected drafts
    go, and older placeholders stay.

    Args:
        output_token_ids: a request's output ids, ending in -1 placeholders.
        new_ids: that request's row of the step's sampled ids; -1 marks unused (rejected) slots.
        num_slots: the newest placeholders the step's valid ids replace; default as many as there are valid ids.
    """
    if not new_ids:
        return
    num_sampled_ids = len(new_ids) if new_ids[-1] != -1 else new_ids.index(-1)
    num_placeholders = 0
    while (num_placeholders < len(output_token_ids) and output_token_ids[-1 - num_placeholders] == -1):
        num_placeholders += 1
    num_to_replace = min(num_sampled_ids if num_slots is None else num_slots, num_placeholders)
    if num_to_replace:
        output_token_ids[len(output_token_ids) - num_to_replace:] = new_ids[:min(num_sampled_ids, num_to_replace)]


class HPUMultiGroupBlockTable(MultiGroupBlockTable):
    """MultiGroupBlockTable that splits KV-manager blocks into kernel blocks.

    vLLM #57169 dropped virtual block splitting (``kernel_block_sizes``) from
    the block table. HPU hybrid models still address the KV cache in kernel
    blocks, so each group's table is built at its kernel block size and every
    manager block id ``b`` is expanded to ``b * r + [0, r)``, with
    ``r = block_size // kernel_block_size``.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_num_batched_tokens: int,
        pin_memory: bool,
        device: torch.device,
        block_sizes: list[int],
        kernel_block_sizes: list[int],
        max_num_blocks: list[int],
    ) -> None:
        if len(kernel_block_sizes) != len(block_sizes):
            raise ValueError(f"kernel_block_sizes length ({len(kernel_block_sizes)}) "
                             f"must match block_sizes length ({len(block_sizes)})")
        for block_size, kernel_block_size in zip(block_sizes, kernel_block_sizes):
            if block_size % kernel_block_size != 0:
                raise ValueError(f"kernel_block_size {kernel_block_size} must divide "
                                 f"block_size {block_size} evenly")
        self.blocks_per_kv_block = [b // k for b, k in zip(block_sizes, kernel_block_sizes)]
        super().__init__(max_num_reqs=max_num_reqs,
                         max_num_batched_tokens=max_num_batched_tokens,
                         pin_memory=pin_memory,
                         device=device,
                         block_sizes=kernel_block_sizes,
                         max_num_blocks=[n * r for n, r in zip(max_num_blocks, self.blocks_per_kv_block)])

    def _to_kernel_blocks(self, block_ids: Sequence[list[int]]) -> tuple[list[int], ...]:
        mapped = []
        for ids, ratio in zip(block_ids, self.blocks_per_kv_block):
            if ratio == 1 or not ids:
                mapped.append(ids)
            else:
                kernel_ids = np.asarray(ids).reshape(-1, 1) * ratio + np.arange(ratio)
                mapped.append(kernel_ids.reshape(-1).tolist())
        return tuple(mapped)

    def append_row(self, block_ids: Sequence[list[int]], row_idx: int) -> None:
        super().append_row(self._to_kernel_blocks(block_ids), row_idx)

    def add_row(self, block_ids: Sequence[list[int]], row_idx: int) -> None:
        super().add_row(self._to_kernel_blocks(block_ids), row_idx)


@dataclass
class CachedRequestState:

    req_id: str
    prompt_token_ids: list[int]
    mm_features: list[MultiModalFeatureSpec]
    sampling_params: Optional[SamplingParams]
    generator: Optional[torch.Generator]

    block_ids: list[list[int]]
    num_computed_tokens: int
    output_token_ids: list[int]

    mrope_positions: Optional[torch.Tensor] = None
    mrope_position_delta: Optional[int] = None

    lora_request: Optional[LoRARequest] = None

    # for pooling models
    pooling_params: PoolingParams | None = None
    pooling_states: PoolingStates | None = None

    def __post_init__(self):
        self.num_prompt_tokens = len(self.prompt_token_ids)
        if self.pooling_params is not None:
            self.pooling_states = PoolingStates()

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + len(self.output_token_ids)

    def get_token_id(self, idx: int) -> int:
        if idx < self.num_prompt_tokens:
            return self.prompt_token_ids[idx]
        else:
            return self.output_token_ids[idx - self.num_prompt_tokens]


class InputBatch:

    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        device: torch.device,
        pin_memory: bool,
        vocab_size: int,
        block_sizes: list[int],  # The block_size of each kv cache group
        kernel_block_sizes: list[int],
        logitsprocs: Optional[LogitsProcessors] = None,
        is_spec_decode: bool = False,
        is_pooling_model: bool = False,
        max_num_blocks_per_req: Optional[list[int]] = None,
        reasoning_config: Optional["ReasoningConfig"] = None,
        num_spec_tokens: int = 0,
    ):
        self.is_pooling_model = is_pooling_model
        self.is_spec_decode = is_spec_decode
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device
        self.pin_memory = pin_memory
        self.vocab_size = vocab_size

        self._req_ids: list[Optional[str]] = []
        self.req_id_to_index: dict[str, int] = {}

        # TODO(woosuk): This buffer could be too large if max_model_len is big.
        # Find a way to reduce the CPU memory usage.
        # This buffer is not directly transferred to the GPU, so it does not
        # need to be pinned.
        self.token_ids_cpu_tensor = torch.zeros(
            (max_num_reqs, max_model_len),
            device="cpu",
            dtype=torch.int32,
            pin_memory=False,
        )
        self.token_ids_cpu = self.token_ids_cpu_tensor.numpy()
        self.num_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_tokens_no_spec = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_prompt_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_computed_tokens_cpu_tensor = torch.zeros(
            (max_num_reqs, ),
            device="cpu",
            dtype=torch.int32,
            pin_memory=pin_memory,
        )
        self.num_computed_tokens_cpu = \
            self.num_computed_tokens_cpu_tensor.numpy()

        # Block table.
        # vLLM #40996 dropped max_model_len from MultiGroupBlockTable and now
        # requires the caller to pass the per-group block count. HPU does not
        # use DCP (cp_world_size == 1), so max_num_blocks reduces to
        # cdiv(max_model_len, block_size) per KV cache group, unless the
        # caller passes the KV cache specs' max_num_blocks_per_req (Mamba
        # groups need 1 + num_speculative_tokens state blocks per request).
        # Both are in KV-manager blocks; HPUMultiGroupBlockTable converts
        # them to kernel blocks.
        if max_num_blocks_per_req is not None:
            assert len(max_num_blocks_per_req) == len(block_sizes)
            max_num_blocks = list(max_num_blocks_per_req)
        else:
            max_num_blocks = [cdiv(max_model_len, block_size) for block_size in block_sizes]
        self.block_table = HPUMultiGroupBlockTable(max_num_reqs=max_num_reqs,
                                                   max_num_batched_tokens=max_num_batched_tokens,
                                                   pin_memory=pin_memory,
                                                   device=device,
                                                   block_sizes=block_sizes,
                                                   kernel_block_sizes=kernel_block_sizes,
                                                   max_num_blocks=max_num_blocks)

        # Sampling-related.
        self.temperature = torch.empty((max_num_reqs, ), dtype=torch.float32, device=device)
        self.temperature_cpu_tensor = torch.empty((max_num_reqs, ),
                                                  dtype=torch.float32,
                                                  device="cpu",
                                                  pin_memory=pin_memory)
        self.temperature_cpu = self.temperature_cpu_tensor.numpy()
        self.greedy_reqs: set[str] = set()
        self.random_reqs: set[str] = set()

        self.top_p = torch.empty((max_num_reqs, ), dtype=torch.float32, device=device)
        self.top_p_cpu_tensor = torch.empty((max_num_reqs, ), dtype=torch.float32, device="cpu", pin_memory=pin_memory)
        self.top_p_cpu = self.top_p_cpu_tensor.numpy()
        self.top_p_reqs: set[str] = set()

        self.top_k = torch.empty((max_num_reqs, ), dtype=torch.int32, device=device)
        self.top_k_cpu_tensor = torch.empty((max_num_reqs, ), dtype=torch.int32, device="cpu", pin_memory=pin_memory)
        self.top_k_cpu = self.top_k_cpu_tensor.numpy()
        self.top_k_reqs: set[str] = set()

        # Frequency penalty related data structures
        self.frequency_penalties = torch.empty((max_num_reqs, ), dtype=torch.float, device=device)
        self.frequency_penalties_cpu_tensor = torch.empty((max_num_reqs, ),
                                                          dtype=torch.float,
                                                          device="cpu",
                                                          pin_memory=pin_memory)
        self.frequency_penalties_cpu = \
            self.frequency_penalties_cpu_tensor.numpy()
        self.frequency_penalties_reqs: set[str] = set()

        # Presence penalty related data structures
        self.presence_penalties = torch.empty((max_num_reqs, ), dtype=torch.float, device=device)
        self.presence_penalties_cpu_tensor = torch.empty((max_num_reqs, ),
                                                         dtype=torch.float,
                                                         device="cpu",
                                                         pin_memory=pin_memory)
        self.presence_penalties_cpu = self.presence_penalties_cpu_tensor.numpy()
        self.presence_penalties_reqs: set[str] = set()

        # Repetition penalty related data structures
        self.repetition_penalties = torch.empty((max_num_reqs, ), dtype=torch.float, device=device)
        self.repetition_penalties_cpu_tensor = torch.empty((max_num_reqs, ),
                                                           dtype=torch.float,
                                                           device="cpu",
                                                           pin_memory=pin_memory)
        self.repetition_penalties_cpu = \
            self.repetition_penalties_cpu_tensor.numpy()
        self.repetition_penalties_reqs: set[str] = set()

        # lora related
        self.request_lora_mapping = np.zeros((self.max_num_reqs, ), dtype=np.int32)
        self.lora_id_to_request_ids: dict[int, set[str]] = {}
        self.lora_id_to_lora_request: dict[int, LoRARequest] = {}

        # req_index -> generator
        # NOTE(woosuk): The indices of the requests that do not have their own
        # generator should not be included in the dictionary.
        self.generators: dict[int, torch.Generator] = {}

        self.num_logprobs: dict[str, int] = {}
        # Token ids whose logprobs a request asks for instead of (or as) its top-k.
        self.logprob_token_ids: dict[str, list[int]] = {}
        # NOTE(rob): num_prompt_logprobs only includes reqs
        # that are currently in the prefill phase.
        self.num_prompt_logprobs: dict[str, int] = {}

        # To accumulate prompt logprobs tensor chunks across prefill steps.
        self.in_progress_prompt_logprobs_cpu: dict[str, LogprobsTensors] = {}

        # Rows added, removed and moved in this step, for the logits processors
        # (min_tokens, logit_bias, min_p). Applied by update_logitsprocs.
        self.batch_update_builder = BatchUpdateBuilder()

        # Set by swap_states, which moves only the CPU copies of the per-row
        # sampling params. The device copies are re-copied before the next
        # selective sampling metadata is built (see _resync_moved_rows).
        self._sampling_rows_moved = False

        # Store provided logitsprocs. If none are provided, initialize empty
        # data structure
        self.logitsprocs = logitsprocs or LogitsProcessors()

        # thinking_token_budget, which vLLM accepts only with reasoning enabled. Keyed by batch row, like the
        # processors, and updated with them.
        reasoning_enabled = reasoning_config is not None and reasoning_config.enabled
        self.thinking_budget_state_holder = maybe_create_thinking_budget_state_holder(
            reasoning_config if reasoning_enabled else None, max_num_reqs, num_spec_tokens, device, pin_memory)

        self.has_allowed_token_ids: set[str] = set()
        # NOTE(lufang): In the mask tensor, if the corresponding token allowed,
        # the value is False. Since we use masked_fill_ to set -inf.
        self.allowed_token_ids_mask: Optional[torch.Tensor] = None
        self.allowed_token_ids_mask_cpu_tensor: Optional[torch.Tensor] = None

        # req_index -> bad_words_token_ids
        self.bad_words_token_ids: dict[int, list[list[int]]] = {}
        self.logits_processing_needs_token_ids = np.zeros(max_num_reqs, dtype=bool)

        self.req_output_token_ids: list[Optional[list[int]]] = []

        # This is updated each time the batch constituents change.
        self.sampling_metadata = self._make_sampling_metadata()
        self.pooling_params: dict[str, PoolingParams] = {}
        self.pooling_states: dict[str, PoolingStates] = {}

        # Cached reference to the GPU tensor of previously sampled tokens
        self.prev_sampled_token_ids: Optional[torch.Tensor] = None
        self.prev_sampled_token_ids_invalid_indices: Optional[set[int]] = None
        self.prev_req_id_to_index: Optional[dict[str, int]] = None

        # Async-scheduling penalty repair (see update_async_output_token_ids):
        # prior step's sampled ids copied to CPU, plus the copy-ready event.
        self.sampled_token_ids_cpu: Optional[torch.Tensor] = None
        self.async_copy_ready_event: Optional[torch.hpu.Event] = None

        self.req_type: dict[str, str] = {}

    @property
    def req_ids(self) -> list[str]:
        # None elements should only be present transiently
        # while performing state updates to the batch.
        return cast(list[str], self._req_ids)

    def add_request(
        self,
        request: "CachedRequestState",
        req_index: Optional[int] = None,
    ) -> int:
        if req_index is None:
            req_index = self.num_reqs
        assert req_index < self.max_num_reqs

        req_id = request.req_id
        if req_index == len(self._req_ids):
            self._req_ids.append(req_id)
            self.req_output_token_ids.append(request.output_token_ids)
        else:
            self._req_ids[req_index] = req_id
            self.req_output_token_ids[req_index] = request.output_token_ids

        self.req_id_to_index[req_id] = req_index
        self._register_add_request(request, req_index)

        # Copy the prompt token ids and output token ids.
        num_prompt_tokens = len(request.prompt_token_ids)
        self.num_prompt_tokens[req_index] = num_prompt_tokens
        self.token_ids_cpu[req_index, :num_prompt_tokens] = request.prompt_token_ids
        start_idx = num_prompt_tokens
        end_idx = start_idx + len(request.output_token_ids)
        self.token_ids_cpu[req_index, start_idx:end_idx] = request.output_token_ids
        #NOTE(kzawora): In non-preemption scenario,
        # self.input_batch.num_prompt_tokens[batch_idx] == self.input_batch.num_tokens[batch_idx].
        # In preemption scenario, we want num_prompt_tokens to also include the tokens emitted before preemption,
        # as that is used as basis for recomputing prefill.
        # With prefix caching a resumed request can have num_computed_tokens > 0 (cache hit on its own blocks),
        # so detect recompute by any gap beyond the last known token rather than num_computed_tokens == 0.
        num_known_tokens = num_prompt_tokens + len(request.output_token_ids)
        if request.num_computed_tokens < num_known_tokens - 1:
            self.num_prompt_tokens[req_index] = num_known_tokens

        # Number of token ids in token_ids_cpu.
        # NOTE(woosuk): This may include spec decode tokens.
        self.num_tokens[req_index] = request.num_tokens
        # Number of tokens without spec decode tokens.
        self.num_tokens_no_spec[req_index] = request.num_tokens

        self.num_computed_tokens_cpu[req_index] = request.num_computed_tokens
        self.block_table.add_row(request.block_ids, req_index)

        if sampling_params := request.sampling_params:
            if sampling_params.sampling_type == SamplingType.GREEDY:
                # Avoid later division by zero.
                self.temperature_cpu[req_index] = -1.0
                self.greedy_reqs.add(req_id)
            else:
                self.temperature_cpu[req_index] = sampling_params.temperature
                self.random_reqs.add(req_id)

            self.top_p_cpu[req_index] = sampling_params.top_p
            if sampling_params.top_p < 1:
                self.top_p_reqs.add(req_id)
            top_k = sampling_params.top_k
            if 0 < top_k < self.vocab_size:
                self.top_k_reqs.add(req_id)
            else:
                top_k = self.vocab_size
            self.top_k_cpu[req_index] = top_k
            self.frequency_penalties_cpu[req_index] = sampling_params.frequency_penalty
            if sampling_params.frequency_penalty != 0.0:
                self.frequency_penalties_reqs.add(req_id)
            self.presence_penalties_cpu[req_index] = sampling_params.presence_penalty
            if sampling_params.presence_penalty != 0.0:
                self.presence_penalties_reqs.add(req_id)
            self.repetition_penalties_cpu[req_index] = sampling_params.repetition_penalty
            if sampling_params.repetition_penalty != 1.0:
                self.repetition_penalties_reqs.add(req_id)

            # NOTE(woosuk): self.generators should not include the requests that
            # do not have their own generator.
            if request.generator is not None:
                self.generators[req_index] = request.generator

            if sampling_params.logprobs is not None:
                self.num_logprobs[req_id] = sampling_params.logprobs
            if sampling_params.logprob_token_ids:
                self.logprob_token_ids[req_id] = sampling_params.logprob_token_ids
            # A request that already has outputs (resumed after preemption, or re-added after a skipped step)
            # sent its prompt logprobs before; scoring the prompt again would send them twice.
            if sampling_params.prompt_logprobs is not None and not request.output_token_ids:
                self.num_prompt_logprobs[req_id] = (sampling_params.prompt_logprobs)

            if sampling_params.allowed_token_ids:
                self.has_allowed_token_ids.add(req_id)
                if self.allowed_token_ids_mask_cpu_tensor is None:
                    # Lazy allocation for this tensor, which can be large.
                    # False means we don't fill with -inf.
                    self.allowed_token_ids_mask = torch.zeros(self.max_num_reqs,
                                                              self.vocab_size,
                                                              dtype=torch.bool,
                                                              device=self.device)
                    self.allowed_token_ids_mask_cpu_tensor = torch.zeros(self.max_num_reqs,
                                                                         self.vocab_size,
                                                                         dtype=torch.bool,
                                                                         device="cpu")
                self.allowed_token_ids_mask_cpu_tensor[req_index] = True
                # False means we don't fill with -inf.
                self.allowed_token_ids_mask_cpu_tensor[req_index][sampling_params.allowed_token_ids] = False
            if sampling_params.bad_words_token_ids:
                self.bad_words_token_ids[req_index] = sampling_params.bad_words_token_ids

        elif pooling_params := request.pooling_params:
            pooling_states = request.pooling_states
            assert pooling_states is not None

            self.pooling_params[req_id] = pooling_params
            self.pooling_states[req_id] = pooling_states
            self.logits_processing_needs_token_ids[req_index] = (pooling_params.requires_token_ids)
        else:
            raise NotImplementedError("Unrecognized request type")

        # Add request lora ID
        if request.lora_request:
            lora_id = request.lora_request.lora_int_id
            if lora_id not in self.lora_id_to_request_ids:
                self.lora_id_to_request_ids[lora_id] = set()

            self.request_lora_mapping[req_index] = lora_id
            self.lora_id_to_request_ids[lora_id].add(request.req_id)
            self.lora_id_to_lora_request[lora_id] = request.lora_request
        else:
            # No LoRA
            self.request_lora_mapping[req_index] = 0
        self._invalidate_prompt_token_ids_cache()
        return req_index

    def _register_add_request(self, request: "CachedRequestState", req_index: int) -> None:
        """Record an added request for the logits processors, as upstream's _register_add_request.

        The runner picks the row itself, filling removed rows first. A refilled row is no longer removed: the
        processors apply additions before removals, so leaving it would drop the new request's state.
        """
        builder = self.batch_update_builder
        if builder.has_removed() and req_index in builder.removed:
            builder.removed.remove(req_index)
        builder.batch_changed = True
        if request.sampling_params:
            # The processors keep the output list itself and read its length every step (min_tokens).
            builder.added.append(
                (req_index, request.sampling_params, request.prompt_token_ids, request.output_token_ids))

    def remove_request(self, req_id: str) -> Optional[int]:
        """This method must always be followed by a call to condense()."""

        req_index = self.req_id_to_index.pop(req_id, None)
        if req_index is None:
            return None
        self.batch_update_builder.removed_append(req_index)
        self._req_ids[req_index] = None
        self.req_output_token_ids[req_index] = None

        self.greedy_reqs.discard(req_id)
        self.random_reqs.discard(req_id)
        self.top_p_reqs.discard(req_id)
        self.top_k_reqs.discard(req_id)
        self.frequency_penalties_reqs.discard(req_id)
        self.presence_penalties_reqs.discard(req_id)
        self.repetition_penalties_reqs.discard(req_id)
        self.generators.pop(req_index, None)
        self.num_logprobs.pop(req_id, None)
        self.logprob_token_ids.pop(req_id, None)
        self.num_prompt_logprobs.pop(req_id, None)
        self.in_progress_prompt_logprobs_cpu.pop(req_id, None)

        # LoRA
        lora_id = self.request_lora_mapping[req_index]
        if lora_id != 0:
            self.lora_id_to_request_ids[lora_id].discard(req_id)
            if len(self.lora_id_to_request_ids[lora_id]) == 0:
                self.lora_id_to_request_ids.pop(lora_id)
                self.lora_id_to_lora_request.pop(lora_id)
            self.request_lora_mapping[req_index] = 0

        if self.is_pooling_model:
            self.pooling_params.pop(req_id, None)
            self.pooling_states.pop(req_id, None)
            return req_index

        self.has_allowed_token_ids.discard(req_id)
        if self.allowed_token_ids_mask_cpu_tensor is not None:
            # False means we don't fill with -inf.
            self.allowed_token_ids_mask_cpu_tensor[req_index].fill_(False)
        self.bad_words_token_ids.pop(req_index, None)
        self.pooling_params.pop(req_id, None)
        self.pooling_states.pop(req_id, None)
        self._invalidate_prompt_token_ids_cache()
        return req_index

    def swap_states(self, i1: int, i2: int) -> None:
        old_id_i1 = self._req_ids[i1]
        old_id_i2 = self._req_ids[i2]
        self._req_ids[i1], self._req_ids[i2] =\
            self._req_ids[i2], self._req_ids[i1]  # noqa
        self.req_output_token_ids[i1], self.req_output_token_ids[i2] =\
            self.req_output_token_ids[i2], self.req_output_token_ids[i1]
        assert old_id_i1 is not None and old_id_i2 is not None
        self.req_id_to_index[old_id_i1], self.req_id_to_index[old_id_i2] =\
            self.req_id_to_index[old_id_i2], self.req_id_to_index[old_id_i1]
        self.num_tokens[i1], self.num_tokens[i2] =\
            self.num_tokens[i2], self.num_tokens[i1]
        self.num_tokens_no_spec[i1], self.num_tokens_no_spec[i2] =\
            self.num_tokens_no_spec[i2], self.num_tokens_no_spec[i1]
        self.num_prompt_tokens[i1], self.num_prompt_tokens[i2] =\
            self.num_prompt_tokens[i2], self.num_prompt_tokens[i1]
        self.num_computed_tokens_cpu[i1], self.num_computed_tokens_cpu[i2] =\
            self.num_computed_tokens_cpu[i2], self.num_computed_tokens_cpu[i1]
        self.temperature_cpu[i1], self.temperature_cpu[i2] =\
            self.temperature_cpu[i2], self.temperature_cpu[i1]
        self.top_p_cpu[i1], self.top_p_cpu[i2] =\
            self.top_p_cpu[i2], self.top_p_cpu[i1]
        self.top_k_cpu[i1], self.top_k_cpu[i2] =\
            self.top_k_cpu[i2], self.top_k_cpu[i1]
        self.frequency_penalties_cpu[i1], self.frequency_penalties_cpu[i2] =\
            self.frequency_penalties_cpu[i2], self.frequency_penalties_cpu[i1]
        self.presence_penalties_cpu[i1], self.presence_penalties_cpu[i2] =\
            self.presence_penalties_cpu[i2], self.presence_penalties_cpu[i1]
        self.repetition_penalties_cpu[i1], self.repetition_penalties_cpu[i2] =\
            self.repetition_penalties_cpu[i2], self.repetition_penalties_cpu[i1]
        if i1 != i2:
            self._sampling_rows_moved = True
            self.batch_update_builder.moved.append((i1, i2, MoveDirectionality.SWAP))

        # NOTE: the following is unsafe
        # self.token_ids_cpu[i1, ...], self.token_ids_cpu[i2, ...], =\
        #     self.token_ids_cpu[i2, ...], self.token_ids_cpu[i1, ...]
        # instead, we need to temporiarily copy the data for one of the indices
        # TODO(lucas): optimize this by only copying valid indices
        tmp = self.token_ids_cpu[i1, ...].copy()
        self.token_ids_cpu[i1, ...] = self.token_ids_cpu[i2, ...]
        self.token_ids_cpu[i2, ...] = tmp

        swap_dict_values(self.generators, i1, i2)
        swap_dict_values(self.bad_words_token_ids, i1, i2)

        self.request_lora_mapping[i1], self.request_lora_mapping[i2] =\
            self.request_lora_mapping[i2], self.request_lora_mapping[i1]

        if self.is_pooling_model:
            # Sampling and logits parameters don't apply to pooling models.
            return

        if self.allowed_token_ids_mask_cpu_tensor is not None:
            self.allowed_token_ids_mask_cpu_tensor[i1], \
                self.allowed_token_ids_mask_cpu_tensor[i2] =\
                self.allowed_token_ids_mask_cpu_tensor[i2], \
                self.allowed_token_ids_mask_cpu_tensor[i1]
        self.block_table.swap_row(i1, i2)

    def condense(self, empty_req_indices: list[int]) -> None:
        num_reqs = self.num_reqs
        if num_reqs == 0:
            # The batched states are empty.
            self._req_ids.clear()
            self.req_output_token_ids.clear()
            return

        # NOTE(woosuk): This function assumes that the empty_req_indices
        # is sorted in descending order.
        last_req_index = num_reqs + len(empty_req_indices) - 1
        while empty_req_indices:
            # Find the largest non-empty index.
            while last_req_index in empty_req_indices:
                last_req_index -= 1

            # Find the smallest empty index.
            empty_index = empty_req_indices.pop()
            if empty_index >= last_req_index:
                break

            # Swap the states.
            req_id = self._req_ids[last_req_index]
            output_token_ids = self.req_output_token_ids[last_req_index]
            assert req_id is not None
            self._req_ids[empty_index] = req_id
            self._req_ids[last_req_index] = None
            self.req_output_token_ids[empty_index] = output_token_ids
            self.req_output_token_ids[last_req_index] = None
            self.req_id_to_index[req_id] = empty_index

            num_tokens = self.num_tokens[last_req_index]
            self.token_ids_cpu[empty_index, :num_tokens] = self.token_ids_cpu[last_req_index, :num_tokens]
            self.num_tokens[empty_index] = num_tokens
            self.num_tokens_no_spec[empty_index] = self.num_tokens_no_spec[last_req_index]
            self.num_prompt_tokens[empty_index] = self.num_prompt_tokens[last_req_index]
            self.num_computed_tokens_cpu[empty_index] = self.num_computed_tokens_cpu[last_req_index]
            self.block_table.move_row(last_req_index, empty_index)
            self.temperature_cpu[empty_index] = self.temperature_cpu[last_req_index]
            self.top_p_cpu[empty_index] = self.top_p_cpu[last_req_index]
            self.top_k_cpu[empty_index] = self.top_k_cpu[last_req_index]
            self.frequency_penalties_cpu[empty_index] = self.frequency_penalties_cpu[last_req_index]
            self.presence_penalties_cpu[empty_index] = self.presence_penalties_cpu[last_req_index]
            self.repetition_penalties_cpu[empty_index] = self.repetition_penalties_cpu[last_req_index]
            generator = self.generators.pop(last_req_index, None)
            if generator is not None:
                self.generators[empty_index] = generator

            self.request_lora_mapping[empty_index] = self.request_lora_mapping[last_req_index]

            if self.is_pooling_model:
                last_req_index -= 1
                # Sampling state not used by pooling models.
                continue

            # The filled row is no longer removed; its new request moved in from last_req_index.
            builder = self.batch_update_builder
            if empty_index in builder.removed:
                builder.removed.remove(empty_index)
            builder.moved.append((last_req_index, empty_index, MoveDirectionality.UNIDIRECTIONAL))

            if self.allowed_token_ids_mask_cpu_tensor is not None:
                self.allowed_token_ids_mask_cpu_tensor[empty_index] = self.allowed_token_ids_mask_cpu_tensor[
                    last_req_index]

            bad_words_token_ids = self.bad_words_token_ids.pop(last_req_index, None)
            if bad_words_token_ids is not None:
                self.bad_words_token_ids[empty_index] = bad_words_token_ids
            # Decrement last_req_index since it is now empty.
            last_req_index -= 1

        # Trim lists to the batch size.
        del self._req_ids[self.num_reqs:]
        del self.req_output_token_ids[self.num_reqs:]
        self._invalidate_prompt_token_ids_cache()

    def refresh_sampling_metadata(self):
        """Rebuild the sampling metadata after the batch changed.

        The logits processors get the batch changes from update_logitsprocs instead: HPU reorders the batch after this.
        """
        self._invalidate_prompt_token_ids_cache()
        self.sampling_metadata = self._make_sampling_metadata()
        self._sampling_rows_moved = False

    def update_logitsprocs(self) -> None:
        """Hand the batch changes recorded since the last call to the logits processors.

        Their state is keyed by batch row, so call this after the last reorder of a step and before its first
        sampler call, and also before the next step changes the batch, for a step that did not sample. The
        processors run every time, with or without changes: min_tokens drops a request that reached its minimum.
        """
        if self.is_pooling_model:
            self.batch_update_builder.reset()
            return
        batch_update = self.batch_update_builder.get_and_reset(self.num_reqs)
        if self.thinking_budget_state_holder is not None:
            sync_thinking_budget(self.thinking_budget_state_holder, batch_update)
        for processor in self.logitsprocs.all:
            processor.update_state(batch_update)

    def _make_sampling_metadata(self) -> SamplingMetadata:
        num_reqs = self.num_reqs
        if not self.all_greedy:
            temperature = async_h2d_copy(self.temperature_cpu_tensor, self.temperature)[:num_reqs]
        else:
            temperature = None
        if not self.no_top_p:
            async_h2d_copy(self.top_p_cpu_tensor, self.top_p)
        if not self.no_top_k:
            async_h2d_copy(self.top_k_cpu_tensor, self.top_k)

        if not self.no_penalties:
            # Since syncing these tensors is expensive only copy them
            # if necessary i.e. if there are requests which require
            # penalties to be applied during sampling.
            async_h2d_copy(self.frequency_penalties_cpu_tensor, self.frequency_penalties)
            async_h2d_copy(self.presence_penalties_cpu_tensor, self.presence_penalties)
            async_h2d_copy(self.repetition_penalties_cpu_tensor, self.repetition_penalties)

            # The prompt tokens are used only for applying penalties during
            # the sampling process. Hence copy these tensors only when
            # there are requests which need penalties to be applied.
            prompt_token_ids_cpu = self._make_prompt_token_ids_cpu_tensor()
            prompt_token_ids = prompt_token_ids_cpu.to(device=self.device, non_blocking=True)
        else:
            prompt_token_ids_cpu = None
            prompt_token_ids = None

        allowed_token_ids_mask: Optional[torch.Tensor] = None
        if not self.no_allowed_token_ids:
            assert self.allowed_token_ids_mask is not None
            async_h2d_copy(self.allowed_token_ids_mask_cpu_tensor, self.allowed_token_ids_mask)
            allowed_token_ids_mask = self.allowed_token_ids_mask[:num_reqs]

        return SamplingMetadata(
            temperature=temperature,
            all_greedy=self.all_greedy,
            all_random=self.all_random,
            top_p=None if self.no_top_p else self.top_p[:num_reqs],
            top_k=None if self.no_top_k else self.top_k[:num_reqs],
            generators=self.generators,
            max_num_logprobs=self.max_num_logprobs,
            logprob_token_ids={
                self.req_id_to_index[req_id]: token_ids
                for req_id, token_ids in self.logprob_token_ids.items()
            } or None,
            prompt_token_ids=prompt_token_ids,
            frequency_penalties=None if self.no_penalties else self.frequency_penalties[:num_reqs],
            presence_penalties=None if self.no_penalties else self.presence_penalties[:num_reqs],
            repetition_penalties=None if self.no_penalties else self.repetition_penalties[:num_reqs],
            output_token_ids=cast(list[list[int]], self.req_output_token_ids),
            no_penalties=self.no_penalties,
            allowed_token_ids_mask=allowed_token_ids_mask,
            bad_words_token_ids=self.bad_words_token_ids,
            logitsprocs=self.logitsprocs,
        )

    def _get_cached_prompt_token_ids(self) -> Optional[torch.Tensor]:
        """Get or create cached prompt_token_ids tensor.

        This cache is invalidated when the batch composition changes,
        ensuring correctness while improving performance for repeated sampling.
        """
        cache: Optional[torch.Tensor] = getattr(self, '_prompt_token_ids_cache', None)
        if cache is None and not self.no_penalties:
            self._prompt_token_ids_cache = self._make_prompt_token_ids_cpu_tensor()
        return self._prompt_token_ids_cache

    def _invalidate_prompt_token_ids_cache(self):
        """Invalidate the prompt_token_ids cache when batch changes."""
        if hasattr(self, '_prompt_token_ids_cache'):
            self._prompt_token_ids_cache = None

    def _resync_moved_rows(self) -> None:
        """Copy every row's sampling params to the device after swap_states.

        swap_states moves only the CPU copies. The device copies are otherwise
        refreshed only when skip_copy is False (a request joined or left), so a
        row that changed owner on any other step would be sampled with the
        previous owner's temperature, top_p, top_k and penalties. Whole tensors
        are copied so the shapes stay fixed.
        """
        async_h2d_copy(self.temperature_cpu_tensor, self.temperature)
        async_h2d_copy(self.top_p_cpu_tensor, self.top_p)
        async_h2d_copy(self.top_k_cpu_tensor, self.top_k)
        if not self.no_penalties:
            async_h2d_copy(self.frequency_penalties_cpu_tensor, self.frequency_penalties)
            async_h2d_copy(self.presence_penalties_cpu_tensor, self.presence_penalties)
            async_h2d_copy(self.repetition_penalties_cpu_tensor, self.repetition_penalties)
        # The cached prompt token ids are in row order too.
        self._invalidate_prompt_token_ids_cache()
        self._sampling_rows_moved = False

    def make_selective_sampling_metadata(
            self,
            req_id_output_token_ids: list[tuple[str, list[int]]],
            skip_copy: bool = False,
            spec_decode: bool = False,
            discarded_rows: Collection[int] = (),
    ) -> SamplingMetadata:
        """Sampling metadata for one sampling call, whose row i is request req_id_output_token_ids[i].

        spec_decode: the call is the rejection sampler's, see thinking_budget_for_call.
        discarded_rows: batch rows whose sample is thrown away (async scheduling's forced row of a prefill chunk
            that does not finish its prompt). They draw from the shared random stream, not from the request's
            generator, so a seeded request's stream advances only for the tokens it keeps.
        """
        if self._sampling_rows_moved:
            self._resync_moved_rows()
        req_indices: list[int] = [self.req_id_to_index[req_id] for req_id, _ in req_id_output_token_ids]
        # One asynchronous copy of the indices for every per-request tensor.
        # Indexing a device tensor with the Python list instead makes each one
        # a synchronous copy, which stalls the host on every step.
        idx = async_h2d_copy(req_indices, dtype=torch.long, device=self.device)
        prompt_token_ids = None
        # Fast path for trivial selections: the identity prefix
        # (req_indices == [0..n)) and the single-row broadcast (all indices
        # equal) can be updated and read with plain slices instead of the
        # eager index-op family (index_copy_ updates and index_select
        # gathers). The slices are semantically identical for these
        # selections and avoid launching HPU eager index kernels in the
        # common unpadded / single-request cases.
        num_selected = len(req_indices)
        identity_selection = req_indices == list(range(num_selected))
        broadcast_selection = num_selected > 0 and req_indices.count(req_indices[0]) == num_selected
        if not skip_copy:
            if identity_selection:
                self.temperature[:num_selected].copy_(self.temperature_cpu_tensor[:num_selected], non_blocking=True)
                self.top_p[:num_selected].copy_(self.top_p_cpu_tensor[:num_selected], non_blocking=True)
                self.top_k[:num_selected].copy_(self.top_k_cpu_tensor[:num_selected], non_blocking=True)
            elif broadcast_selection:
                row = req_indices[0]
                self.temperature[row].copy_(self.temperature_cpu_tensor[row], non_blocking=True)
                self.top_p[row].copy_(self.top_p_cpu_tensor[row], non_blocking=True)
                self.top_k[row].copy_(self.top_k_cpu_tensor[row], non_blocking=True)
            else:
                async_h2d_update(self.temperature_cpu_tensor, self.temperature, req_indices, indices_device=idx)
                async_h2d_update(self.top_p_cpu_tensor, self.top_p, req_indices, indices_device=idx)
                async_h2d_update(self.top_k_cpu_tensor, self.top_k, req_indices, indices_device=idx)
            if not self.no_penalties:
                # Since syncing these tensors is expensive only copy them
                # if necessary i.e. if there are requests which require
                # penalties to be applied during sampling.
                async_h2d_update(self.frequency_penalties_cpu_tensor,
                                 self.frequency_penalties,
                                 req_indices,
                                 indices_device=idx)
                async_h2d_update(self.presence_penalties_cpu_tensor,
                                 self.presence_penalties,
                                 req_indices,
                                 indices_device=idx)
                async_h2d_update(self.repetition_penalties_cpu_tensor,
                                 self.repetition_penalties,
                                 req_indices,
                                 indices_device=idx)
                # The prompt tokens are used only for applying penalties during
                # the sampling process. Hence copy these tensors only when
                # there are requests which need penalties to be applied.
                prompt_token_ids = self._make_prompt_token_ids_cpu_tensor()[req_indices].to(device=self.device,
                                                                                            non_blocking=True)
        else:
            # Even with skip_copy=True, we need prompt_token_ids for penalties
            if not self.no_penalties:
                cached_tensor = self._get_cached_prompt_token_ids()
                prompt_token_ids = cached_tensor[req_indices].to(
                    device=self.device, non_blocking=True) if cached_tensor is not None else None
            else:
                prompt_token_ids = None

        output_token_ids: list[list[int]] = []
        # Only penalty, bad-words and thinking-budget rows read their outputs. The penalty tensor is padded to the
        # longest list, and under async scheduling a row that decoded with no such consumer in the batch keeps a run
        # of -1s as long as its output. Every other row gets an empty list: its penalties are neutral, so the result
        # is the same.
        budgeted = budgeted_rows(self.thinking_budget_state_holder)
        for (req_id, output_tokens), req_idx in zip(req_id_output_token_ids, req_indices):
            assert req_id is not None
            # Currently we create a tensor for output_token_ids from scratch
            # at each step. However, for the penalties computation what we
            # need is stats about the token ids present in the output. This
            # stats can be maintained incrementally instead of computing it
            # from scratch at each step.
            # TODO - Replace this with incremental update to output token
            # statistics.
            if (req_id in self.frequency_penalties_reqs or req_id in self.presence_penalties_reqs
                    or req_id in self.repetition_penalties_reqs or req_idx in self.bad_words_token_ids
                    or req_idx in budgeted):
                output_token_ids.append(output_tokens)
            else:
                output_token_ids.append([])

        allowed_token_ids_mask: Optional[torch.Tensor] = None
        if not self.no_allowed_token_ids:
            assert self.allowed_token_ids_mask is not None
            assert self.allowed_token_ids_mask_cpu_tensor is not None
            async_h2d_update(self.allowed_token_ids_mask_cpu_tensor,
                             self.allowed_token_ids_mask,
                             req_indices,
                             indices_device=idx)
            allowed_token_ids_mask = self.allowed_token_ids_mask.index_select(0, idx)
        # Keyed by row in this selection. A padded selection repeats its first
        # request, so only the first occurrence of each request gets an entry.
        bad_words_token_ids: dict[int, list[list[int]]] = {}
        if self.bad_words_token_ids:
            seen: set[int] = set()
            for i, req_idx in enumerate(req_indices):
                if req_idx not in seen and req_idx in self.bad_words_token_ids:
                    bad_words_token_ids[i] = self.bad_words_token_ids[req_idx]
                seen.add(req_idx)
        # Same keying as bad words. None keeps the sampler's exact-id path off for selections without such a request.
        logprob_token_ids: dict[int, list[int]] = {}
        if self.logprob_token_ids:
            seen_req_ids: set[str] = set()
            for i, (req_id, _) in enumerate(req_id_output_token_ids):
                if req_id not in seen_req_ids and req_id in self.logprob_token_ids:
                    logprob_token_ids[i] = self.logprob_token_ids[req_id]
                seen_req_ids.add(req_id)
        # Same keying again: each padded duplicate would draw one more sample from the request's stream, so a
        # seeded request's output would depend on the padded batch size.
        generators: dict[int, torch.Generator] = {}
        if self.generators:
            seen_rows: set[int] = set()
            for i, req_idx in enumerate(req_indices):
                generator = self.generators.get(req_idx)
                if req_idx not in seen_rows and req_idx not in discarded_rows and generator is not None:
                    generators[i] = generator
                seen_rows.add(req_idx)
        if identity_selection:
            temperature = self.temperature[:num_selected]
            top_p = None if self.no_top_p else self.top_p[:num_selected]
            top_k = None if self.no_top_k else self.top_k[:num_selected]
        elif broadcast_selection:
            row = req_indices[0]
            temperature = self.temperature[row].repeat(num_selected)
            top_p = None if self.no_top_p else self.top_p[row].repeat(num_selected)
            top_k = None if self.no_top_k else self.top_k[row].repeat(num_selected)
        else:
            temperature = self.temperature.index_select(0, idx)
            top_p = None if self.no_top_p else self.top_p.index_select(0, idx)
            top_k = None if self.no_top_k else self.top_k.index_select(0, idx)
        return SamplingMetadata(
            temperature=temperature,
            all_greedy=self.all_greedy,
            all_random=self.all_random,
            top_p=top_p,
            top_k=top_k,
            generators=generators,
            max_num_logprobs=self.max_num_logprobs,
            logprob_token_ids=logprob_token_ids or None,
            prompt_token_ids=prompt_token_ids,
            frequency_penalties=None if self.no_penalties else self.frequency_penalties.index_select(0, idx),
            presence_penalties=None if self.no_penalties else self.presence_penalties.index_select(0, idx),
            repetition_penalties=None if self.no_penalties else self.repetition_penalties.index_select(0, idx),
            output_token_ids=cast(list[list[int]], output_token_ids),
            no_penalties=self.no_penalties,
            allowed_token_ids_mask=allowed_token_ids_mask,
            bad_words_token_ids=bad_words_token_ids,
            logitsprocs=logitsprocs_for_call(self.logitsprocs, req_indices, self.num_reqs, self.device),
            thinking_budget_state_holder=thinking_budget_for_call(self.thinking_budget_state_holder, req_indices,
                                                                  spec_decode),
        )

    def set_async_sampled_token_ids(
        self,
        sampled_token_ids_cpu: torch.Tensor,
        async_copy_ready_event: "torch.hpu.Event",
    ) -> None:
        """Stash the prior step's sampled tokens for async penalty repair.

        Ported from the identically named method in vLLM's V1 GPU runner
        (vendored as vllm_gaudi/v1/_vendored/worker/gpu_input_batch.py). Async
        scheduling copies the sampled ids to CPU without a blocking sync; keep
        the CPU tensor and its copy-ready event so update_async_output_token_ids
        can splice the real ids in later. Cleared when no consumer reads
        output_token_ids (no penalties, bad_words or thinking budget), so the
        fast path skips the per-step sync.

        Args:
            sampled_token_ids_cpu: prior step's sampled ids, shape (num_reqs, 1).
            async_copy_ready_event: event recorded after the non-blocking
                device-to-host copy was enqueued.
        """
        if self.needs_output_token_ids:
            self.sampled_token_ids_cpu = sampled_token_ids_cpu
            self.async_copy_ready_event = async_copy_ready_event
        else:
            self.sampled_token_ids_cpu = None
            self.async_copy_ready_event = None

    def update_async_output_token_ids(self, num_slots: Optional[Sequence[int]] = None) -> None:
        """Splice the prior step's real sampled ids over the -1 placeholders.

        num_slots: async speculative decoding, per row of the prior step: the
        placeholders the scheduler counted for it (1 + its drafts), see
        splice_placeholders.

        Ported from the identically named method in vLLM's V1 GPU runner
        (vendored as vllm_gaudi/v1/_vendored/worker/gpu_input_batch.py). Under
        async scheduling the runner appends a -1 to each request's
        output_token_ids after sampling, because the real id is still being
        copied to CPU. Called right before the sampler reads output_token_ids
        for penalties: synchronize on the copy-ready event and replace the
        placeholders. No-op when no consumer reads output_token_ids
        (sampled_token_ids_cpu left None by set_async_sampled_token_ids) or
        there is no prior step to repair.

        Only the newest placeholders are replaced: a request that decoded
        while no consumer was in the batch keeps its older -1s, so its list
        still matches its KV cache when it is re-added after a skipped step.
        The penalty kernel maps -1 to its pad id.
        """
        if self.sampled_token_ids_cpu is None or self.prev_req_id_to_index is None:
            # Output token ids not needed or not async scheduling.
            return

        sampled_token_ids = None
        for index, req_id in enumerate(self.req_ids):
            prev_index = self.prev_req_id_to_index.get(req_id)
            if prev_index is None:
                continue
            req_output_token_ids = self.req_output_token_ids[index]
            if not req_output_token_ids or req_output_token_ids[-1] != -1:
                # Final output id is not a placeholder; nothing to repair
                # (e.g. a freshly resumed request re-synced from the scheduler).
                continue
            if sampled_token_ids is None:
                assert self.async_copy_ready_event is not None
                self.async_copy_ready_event.synchronize()
                sampled_token_ids = self.sampled_token_ids_cpu.tolist()
            splice_placeholders(req_output_token_ids, sampled_token_ids[prev_index],
                                None if num_slots is None else num_slots[prev_index])

    def get_pooling_params(self) -> list[PoolingParams]:
        assert len(self.req_ids) == len(self.pooling_params)
        return [self.pooling_params[req_id] for req_id in self.req_ids]

    def get_pooling_states(self) -> list[PoolingStates]:
        assert len(self.req_ids) == len(self.pooling_states)
        return [self.pooling_states[req_id] for req_id in self.req_ids]

    def get_pooling_metadata(self) -> PoolingMetadata:
        pooling_params = self.get_pooling_params()
        pooling_states = self.get_pooling_states()
        prompt_token_ids_cpu = None
        if any(p.requires_token_ids for p in pooling_params):
            prompt_token_ids_cpu = self._make_prompt_token_ids_cpu_tensor()

        return PoolingMetadata(
            prompt_lens=torch.from_numpy(self.num_prompt_tokens[:self.num_reqs]).to(self.device),
            prompt_token_ids=self.sampling_metadata.prompt_token_ids,
            prompt_token_ids_cpu=prompt_token_ids_cpu,
            pooling_params=pooling_params,
            pooling_states=pooling_states,
        )

    def _make_prompt_token_ids_cpu_tensor(self) -> torch.Tensor:
        max_prompt_len = self.num_prompt_tokens[:self.num_reqs].max()
        prompt_token_ids_cpu_tensor = torch.empty(
            (self.num_reqs, max_prompt_len),
            device="cpu",
            dtype=torch.int64,
            pin_memory=self.pin_memory,
        )
        prompt_token_ids = prompt_token_ids_cpu_tensor.numpy()
        prompt_token_ids[:] = self.token_ids_cpu[:self.num_reqs, :max_prompt_len]
        # Use the value of vocab_size as a pad since we don't have a
        # token_id of this value.
        for i in range(self.num_reqs):
            prompt_token_ids[i, self.num_prompt_tokens[i]:] = self.vocab_size
        return prompt_token_ids_cpu_tensor

    def make_lora_inputs(self,
                         num_scheduled_tokens: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...], set[LoRARequest]]:
        """
        Given the num_scheduled_tokens for each request in the batch, return
        datastructures used to activate the current LoRAs.
        Returns:
            1. prompt_lora_mapping: A tuple of size self.num_reqs where,
               prompt_lora_mapping[i] is the LoRA id to use for the ith prompt.
            2. token_lora_mapping: A tuple of size np.sum(num_scheduled_tokens)
               where, token_lora_mapping[i] is the LoRA id to use for ith token.
            3. lora_requests: Set of relevant LoRA requests.
        """

        req_lora_mapping = self.request_lora_mapping[:self.num_reqs]
        prompt_lora_mapping = tuple(req_lora_mapping)
        token_lora_mapping = tuple(req_lora_mapping.repeat(num_scheduled_tokens))
        active_lora_requests: set[LoRARequest] = set(self.lora_id_to_lora_request.values())

        return prompt_lora_mapping, token_lora_mapping, active_lora_requests

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    @property
    def all_greedy(self) -> bool:
        return len(self.random_reqs) == 0

    @property
    def all_random(self) -> bool:
        return len(self.greedy_reqs) == 0

    @property
    def no_top_p(self) -> bool:
        return len(self.top_p_reqs) == 0

    @property
    def no_top_k(self) -> bool:
        return len(self.top_k_reqs) == 0

    @property
    def no_penalties(self) -> bool:
        return (len(self.presence_penalties_reqs) == 0 and len(self.frequency_penalties_reqs) == 0
                and len(self.repetition_penalties_reqs) == 0)

    @property
    def needs_output_token_ids(self) -> bool:
        """Whether any sampler consumer reads output_token_ids this batch.

        Penalties, bad_words and the thinking-token budget read it, so the -1
        placeholders must be repaired before sampling if any is active for any
        request.

        Upstream also ORs in a custom-logitsprocs flag. HPU refuses custom
        logits processors, and of the builtin ones only min_tokens reads the
        outputs, for their count, which the placeholders keep right.
        """
        holder = self.thinking_budget_state_holder
        return (not self.no_penalties or bool(self.bad_words_token_ids)
                or (holder is not None and holder.has_tracked_requests()))

    @property
    def max_num_logprobs(self) -> Optional[int]:
        return max(self.num_logprobs.values()) if self.num_logprobs else None

    @property
    def no_prompt_logprob(self) -> bool:
        return not self.num_prompt_logprobs

    @property
    def no_allowed_token_ids(self) -> bool:
        return len(self.has_allowed_token_ids) == 0
