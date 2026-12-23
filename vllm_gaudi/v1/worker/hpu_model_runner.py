# SPDX-License-Identifier: Apache-2.0
import collections
from collections.abc import Mapping
import copy
import contextlib
from copy import deepcopy
import functools
from functools import partial, wraps
import itertools
import math
import os
import time
from contextlib import suppress
from tqdm import tqdm
from dataclasses import dataclass, field, fields, replace
from typing import (TYPE_CHECKING, Any, Callable, NamedTuple, Optional, TypeAlias, Union, cast)
if os.getenv("QUANT_CONFIG", None) is not None:
    from neural_compressor.torch.quantization import finalize_calibration
else:
    finalize_calibration = None
import types

import habana_frameworks.torch as htorch
import habana_frameworks.torch.internal.bridge_config as bc
import numpy as np
import torch
import torch.distributed
import torch.nn.functional as F
import torch.nn as nn
import vllm_gaudi.envs as gaudi_envs
import vllm_gaudi.extension.environment as environment
from vllm_gaudi.kimi_k3_gate import is_kimi_k3_model_config
from vllm_gaudi.patches import ensure_kimi_k3_patches, report_kimi_patches, report_kimi_patches_on_load_failure
from vllm_gaudi.extension.bucketing.common import HPUBucketingManager
from vllm_gaudi.ops.hpu_kda_pytorch import attn_res_layer_variants, tag_kda_cache_groups
from vllm_gaudi.extension.defragmentation import OnlineDefragmenter
from vllm_gaudi.extension.profiler import (HabanaHighLevelProfiler, HabanaMemoryProfiler, HabanaProfilerCounterHelper,
                                           format_bytes, setup_profiler)
from vllm_gaudi.extension.runtime import clear_config, finalize_config, get_config
from vllm_gaudi.extension.utils import align_and_pad, pad_list, with_default
from vllm_gaudi.extension.debug import init_debug_logger
from vllm_gaudi.v1.worker.hpu_dp_utils import set_hpu_dp_metadata
from vllm_gaudi.v1.worker.hpu_weight_page_cache import drop_weight_page_cache_during_load
from vllm_gaudi.v1.worker.kv_block_layout import attn_pad_ids, contiguous_dummy_decode_layout, pad_slot_cycle

from vllm.v1.attention.backend import AttentionBackend, AttentionType
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention import MLAAttention
from vllm.v1.attention.selector import get_attn_backend

from vllm.config import (VllmConfig, get_layers_from_vllm_config, update_config)
from vllm.config.multimodal import ImageDummyOptions, VideoDummyOptions
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.distributed.kv_transfer import (get_kv_transfer_group, has_kv_transfer_group)
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe.layer import MoERunner
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.vocab_parallel_embedding import (VocabParallelEmbedding)
from vllm.model_executor.model_loader import get_model, get_model_loader
from vllm.platforms import current_platform
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (BatchedTensorInputs, MultiModalKwargsItem)
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingType
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, get_dtype_size
from vllm.utils.import_utils import LazyLoader
from vllm_gaudi.utils import (HPUCompileConfig, is_fake_hpu, async_h2d_copy, getattr_nested, setattr_nested)
from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
from vllm_gaudi.v1.sample import hpu_rejection_sampler
from vllm.v1.attention.backends.utils import create_fast_prefill_custom_backend
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    MambaSpec,
)
from vllm.v1.worker.gpu.kv_connector import KVConnector, NO_OP_KV_CONNECTOR, get_kv_connector
from vllm.v1.outputs import (EMPTY_MODEL_RUNNER_OUTPUT, LogprobsLists, LogprobsTensors, DraftTokenIds,
                             ModelRunnerOutput, AsyncModelRunnerOutput, KVConnectorOutput)
from vllm.v1.pool.metadata import PoolingMetadata
from vllm_gaudi.v1._vendored.sample.metadata import SamplingMetadata
from vllm.v1.worker.utils import bind_kv_cache, add_kv_sharing_layers_to_kv_cache_groups
from vllm.v1.utils import CpuGpuBuffer
from vllm_gaudi.v1.worker.hpu_input_batch import InputBatch, CachedRequestState, splice_placeholders
from vllm.distributed.parallel_state import get_pp_group, get_dp_group, get_tp_group
from vllm.sequence import IntermediateTensors
from vllm.model_executor.models.interfaces import (supports_eagle3, supports_transcription)
from vllm.model_executor.models.interfaces_base import (VllmModelForPooling, is_pooling_model, is_text_generation_model)
from vllm.tasks import GenerationTask, PoolingTask, SupportedTask
from vllm.v1.worker.utils import (AttentionGroup, prepare_kernel_block_sizes, sanity_check_mm_encoder_outputs)
from vllm_gaudi.v1._vendored.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID, RejectionSampler
from vllm_gaudi.v1._vendored.spec_decode.eagle import EagleProposer
from vllm_gaudi.v1._vendored.spec_decode.metadata import SpecDecodeMetadata
from vllm_gaudi.v1._vendored.spec_decode.ngram_proposer import NgramProposer
from vllm_gaudi.v1.spec_decode.methods import uses_eagle_proposer
from vllm_gaudi.v1._vendored.sample.sampler import Sampler
from vllm_gaudi.v1._vendored.sample.logits_processor import LogitsProcessors, build_logitsprocs
from torch.nn.utils.rnn import pad_sequence
from vllm.v1.core.sched.output import NewRequestData
from vllm.sampling_params import SamplingParams
from vllm.pooling_params import PoolingParams
from vllm.lora.layers import LoRAMapping
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager
from vllm.model_executor.models import supports_lora, supports_multimodal
from vllm_gaudi.extension.ops import LoraMask as LoraMask
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.distributed.kv_transfer.kv_connector.utils import get_transferred_mrope_position_delta
from vllm.v1.core.sched.output import GrammarOutput
from vllm_gaudi.attention.backends.hpu_attn import HPUAttentionImpl

if TYPE_CHECKING:
    import xgrammar as xgr
    import xgrammar.kernels.apply_token_bitmask_inplace_torch_compile as xgr_torch_compile  # noqa: E501
    import xgrammar.kernels.apply_token_bitmask_inplace_cpu as xgr_cpu
    from vllm.v1.core.sched.output import SchedulerOutput
else:
    xgr = LazyLoader("xgr", globals(), "xgrammar")
    xgr_cpu = LazyLoader("xgr_cpu", globals(), "xgrammar.kernels.apply_token_bitmask_inplace_cpu")
    xgr_torch_compile = LazyLoader("xgr_torch_compile", globals(),
                                   "xgrammar.kernels.apply_token_bitmask_inplace_torch_compile")

from vllm_gaudi.extension.logger import logger as init_logger
from vllm.model_executor.models.bert import _encode_token_type_ids

logger = init_logger()


def is_interleaved(config: Any) -> bool:
    """Detect if the model with this config uses interleaved attention.

    Restores the helper removed from ``vllm.transformers_utils.config`` by
    upstream vLLM PR #49803 (commit ``26d725c334``), which inlined the check
    at its former call sites. vllm-gaudi still relies on it in three places.

    Args:
        config: A ``PretrainedConfig`` (or any config exposing
            ``get_text_config``).

    Returns:
        True if the text config declares more than one distinct layer type.
    """
    text_config = config.get_text_config()
    if layer_types := getattr(text_config, "layer_types", None):
        return len(set(layer_types)) > 1
    return False


try:
    from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorMetadata
except ImportError:
    LMCacheConnectorMetadata = None

_GDN_MAMBA_TYPES: tuple[object, ...] = ("gdn_attention", "linear_attention")
_GDN_ATTN_TYPES: tuple[object, ...] = ("gdn_attention", )
try:
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    _GDN_MAMBA_TYPES = (MambaAttentionBackendEnum.GDN_ATTN, MambaAttentionBackendEnum.LINEAR, "gdn_attention",
                        "linear_attention")
    _GDN_ATTN_TYPES = (MambaAttentionBackendEnum.GDN_ATTN, "gdn_attention")
except (ImportError, AttributeError):
    pass


@dataclass(frozen=True, kw_only=True)
class HPUEncoderOnlyAttentionSpec(AttentionSpec):
    """Runner-only marker for the encoder-only group the HPU runner appends.

    Upstream removed EncoderOnlyAttentionSpec (vLLM #61452) and keeps
    encoder-only layers out of kv_cache_groups; the HPU runner still adds them
    as a group, so the marker tells that group apart from full attention.
    """


def _is_encoder_only_group(group: KVCacheGroup) -> bool:
    spec = next(iter(group.kv_cache_specs.values()), None)
    return isinstance(spec, HPUEncoderOnlyAttentionSpec)


def _is_full_attn_group(group: KVCacheGroup) -> bool:
    return issubclass(group.manager_cls, FullAttentionManager) and not _is_encoder_only_group(group)


def _is_sliding_attn_group(group: KVCacheGroup) -> bool:
    return issubclass(group.manager_cls, SlidingWindowManager)


def _trim_trailing_null_blocks(rows: list[int]) -> list[int]:
    """Drop never-used columns from a sliding block-table row.

    Retained sliding-window blocks fill columns 0..L-1 in order (freed
    blocks are popped from the front of the manager's block list), and
    column values are engine block ids with 0 reserved for the null block,
    so trailing zeros are never-used columns.
    """
    end = len(rows)
    while end > 0 and rows[end - 1] == 0:
        end -= 1
    return rows[:end]


def sliding_window_slot_ids(rows: list[int],
                            positions: list[int],
                            block_size: int,
                            chunk_end: int,
                            pad_slot_id: int = -1) -> list[int]:
    """Slot ids of `positions` in a window-sized sliding block table.

    `rows` is the request's retained sliding-window block table, tail-aligned
    with the absolute token grid: row `i` covers absolute block `first_kept +
    i`, where `first_kept = ceil(chunk_end / block_size) - len(rows)` and
    `chunk_end` is one past the last token scheduled for this step. Positions
    whose absolute block is outside the retained rows map to `pad_slot_id`.
    """
    if not rows:
        return [pad_slot_id] * len(positions)
    first_kept = cdiv(chunk_end, block_size) - len(rows)
    slots = []
    for pos in positions:
        row = pos // block_size - first_kept
        if 0 <= row < len(rows):
            slots.append(rows[row] * block_size + pos % block_size)
        else:
            slots.append(pad_slot_id)
    return slots


def mamba_reads_chunk_grid(kv_cache_config: KVCacheConfig) -> bool:
    """Whether a mamba layer other than GDN is present. GDN writes one state per
    request and never reads mamba_chunks_to_block_mapping, so only it may resume
    a prefill off the chunk grid."""
    return any(
        isinstance(spec, MambaSpec) and spec.mamba_type not in _GDN_ATTN_TYPES
        for group in kv_cache_config.kv_cache_groups for spec in group.kv_cache_specs.values())


def mamba_prep_initial_states(has_initial_states: torch.Tensor, split_prefill_graph: bool) -> Union[bool, torch.Tensor]:
    """Whether any prefill sequence starts from a cached mamba state, in the
    form hpu_mamba_mixer2 branches on with a plain `if`.

    A Python bool by default: torch.compile specializes the branch, so the
    conv and SSM parts of each mamba layer's prefill compile into one graph.
    With split_prefill_graph (the mamba_split_prefill_graph feature) it stays
    a 0-dim tensor, and the `if` becomes a data-dependent graph break that
    compiles the two parts as separate graphs. has_initial_states is
    expected on the host (the runner passes has_initial_states_cpu), so
    neither form needs a device sync."""
    prep_initial_states = torch.any(has_initial_states)
    return prep_initial_states if split_prefill_graph else bool(prep_initial_states)


def attn_pad_block_id(num_blocks: int, attn_block_size: int, kv_cache_groups: list[KVCacheGroup],
                      kernel_block_size_by_gid: dict[int, int], kv_caches: dict[str, Any]) -> int:
    """Return the attention kernel block that padded decode lanes write to.

    Block tables and slot mappings address kernel blocks: a group with a
    kernel block size splits each KV-manager block into
    spec.block_size // kernel_block_size of them, a group without one is not
    split. The hybrid cache allocates num_blocks * split kernel blocks plus a
    pad block per attention layer, the other layouts num_blocks + 1 manager
    blocks, so kernel block num_blocks * split follows the real ones in both.
    Counted in manager blocks, the pad block would be a real one, and padded
    lanes would overwrite its KV.
    """
    full_attn_groups = [(gid, group) for gid, group in enumerate(kv_cache_groups) if _is_full_attn_group(group)]
    splits = {
        group.block_size // kernel_block_size_by_gid.get(gid, group.block_size)
        for gid, group in full_attn_groups
    }
    if len(splits) > 1:
        raise ValueError(f"Attention groups split KV blocks into different numbers of kernel blocks "
                         f"({sorted(splits)}); a single pad block cannot follow the real blocks of all of them.")
    pad_block_id = num_blocks * next(iter(splits), 1)
    # The KV tensors are flat, one row per slot. Padded lanes write the
    # attn_block_size slots of the pad block, which must lie past the real
    # slots of every attention layer and inside its tensor.
    pad_slots = range(pad_block_id * attn_block_size, (pad_block_id + 1) * attn_block_size)
    for _, group in full_attn_groups:
        num_real_slots = num_blocks * group.block_size
        for layer_name in group.layer_names:
            if layer_name not in kv_caches:
                continue
            kv_cache = kv_caches[layer_name]
            num_slots = (kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache).shape[0]
            if pad_slots.start < num_real_slots or pad_slots.stop > num_slots:
                raise RuntimeError(f"Layer {layer_name}: pad slots {pad_slots.start}-{pad_slots.stop - 1} must "
                                   f"follow its {num_real_slots} real slots within its {num_slots} allocated ones.")
    return pad_block_id


def _uniform_page_attn_groups(kv_cache_config: KVCacheConfig) -> Optional[tuple[list[KVCacheGroup], int]]:
    """Attention groups that share one uniform page size over one backing.

    vLLM core builds multi-group placements as ONE backing allocation that
    every group overlays ("groups alias from byte 0",
    ``vllm.v1.core.kv_cache_planning.get_kv_cache_config_from_groups``):
    ``kv_cache_config.num_blocks`` counts shared-pool pages of
    ``bytes_per_block`` bytes, and every group's block id ``b`` occupies the
    page at byte ``b * bytes_per_block``; a block id is owned by one group at
    a time, so layers of different groups may share the page bytes. Allocating
    one standalone ``num_blocks``-page tensor per layer (the single-group
    convention this runner used before) then needs ``len(groups)`` times the
    memory the scheduler reserved and OOMs on device (the PT_DEVMEM crash of
    the first #1832 device run).

    Returns the decoder attention groups and their common page size in bytes
    when at least two groups exist and every decoder attention layer is a
    plain AttentionSpec with one uniform page size; otherwise None, and the
    caller keeps the legacy per-layer allocation (memory-equivalent for the
    single-group regime it was built for).
    """
    if any(getattr(t, "host_resident", False) for t in kv_cache_config.kv_cache_tensors):
        return None
    groups = [g for g in kv_cache_config.kv_cache_groups if not _is_encoder_only_group(g)]
    if len(groups) < 2:
        return None
    pages: set[int] = set()
    for group in groups:
        specs = list(group.kv_cache_specs.values())
        if not specs:
            return None
        for spec in specs:
            if not isinstance(spec, AttentionSpec) or isinstance(spec, MLAAttentionSpec):
                return None
            pages.add(spec.page_size_bytes)
    if len(pages) != 1:
        return None
    return groups, pages.pop()


def allocate_overlay_kv_caches(
    kv_cache_config: KVCacheConfig,
    groups: list[KVCacheGroup],
    page_bytes: int,
    kernel_block_size_by_gid: dict[int, int],
    num_blocks: int,
    device: torch.device,
    get_kv_cache_shape: Callable[[int, int, int, int], tuple[int, ...]],
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, None, None]], dict[str, Any]]:
    """Allocate shared-backing KV caches for uniform-page attention groups.

    One K and one V backing per layer REGION: the core plan places group g's
    layer l over region l of the same backing as every other group's layer l
    (``KVCacheTensor.layers[l]`` starts at ``offset + l * layer_stride``).
    Every layer's key/value cache is a contiguous view of its region's
    backing at the layer's own kernel granularity, so each view has exactly
    the shape the attention backend expects, while all groups' views of one
    region tile the same page-per-block bytes (block id ``b`` -> the backing's
    block ``b``) -- the overlay the scheduler reserved ``num_blocks`` pages
    of. The page splits into K and V halves: non-MLA attention stores K and V
    symmetrically per head, and the flat-slot views of one group
    (``(slots, num_kv_heads, head_size)``) tile a half exactly, at
    ``kernel_block_size``-slot rows.

    The trailing ``num_blocks`` page of each backing hosts the pad rows that
    every group's ``num_kernel_blocks + 1``-row convention appends: pad lanes
    of all overlaying groups map into that page and never alias a real block.
    """
    num_regions = max((len(t.layers) for t in kv_cache_config.kv_cache_tensors), default=0)
    if num_regions < 1:
        raise ValueError("Overlay KV allocation has no KV cache tensors to place.")
    first_spec = next(spec for group in groups for spec in group.kv_cache_specs.values())
    dtype = first_spec.dtype
    elem_size = get_dtype_size(dtype)
    if any(spec.dtype != dtype for group in groups for spec in group.kv_cache_specs.values()):
        raise ValueError("Overlay KV allocation needs one dtype across the attention groups.")
    page_elems = page_bytes // elem_size
    if page_bytes % elem_size or page_elems % 2:
        raise ValueError(f"Page size {page_bytes} B does not split into K/V halves of {dtype} elements.")
    region_elems = (num_blocks + 1) * (page_elems // 2)
    k_backings = [torch.zeros(region_elems, dtype=dtype, device=device) for _ in range(num_regions)]
    v_backings = [torch.zeros(region_elems, dtype=dtype, device=device) for _ in range(num_regions)]

    group_of_layer: dict[str, tuple[int, KVCacheGroup]] = {
        layer_name: (gid, group)
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
        for layer_name in group.layer_names
    }
    kv_caches: dict[str, tuple[torch.Tensor, torch.Tensor, None, None]] = {}
    layer_rows: dict[str, int] = {}
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        for region, layer_name in enumerate(kv_cache_tensor.layers):
            gid, group = group_of_layer[layer_name]
            spec = group.kv_cache_specs[layer_name]
            attn_kernel_block_size = kernel_block_size_by_gid.get(gid)
            if attn_kernel_block_size is None or attn_kernel_block_size > spec.block_size:
                attn_kernel_block_size = spec.block_size
            if spec.block_size % attn_kernel_block_size:
                raise ValueError(f"Layer {layer_name}: kernel block size {attn_kernel_block_size} "
                                 f"does not divide its block size {spec.block_size}.")
            blocks_per_kv_block = spec.block_size // attn_kernel_block_size
            kv_cache_shape = get_kv_cache_shape(blocks_per_kv_block * num_blocks + 1, attn_kernel_block_size,
                                                spec.num_kv_heads, spec.head_size)
            numel = math.prod(kv_cache_shape)
            if numel > region_elems:
                raise ValueError(f"Layer {layer_name}: view needs {numel} {dtype} elements but a region "
                                 f"backing holds {region_elems} (page {page_bytes} B, num_blocks {num_blocks}).")
            kv_caches[layer_name] = (k_backings[region][:numel].view(kv_cache_shape),
                                     v_backings[region][:numel].view(kv_cache_shape), None, None)
            layer_rows[layer_name] = kv_cache_shape[0]
    stats = {
        "groups": len(groups),
        "regions": num_regions,
        "page_bytes": page_bytes,
        "num_blocks": num_blocks,
        "backing_bytes": 2 * num_regions * region_elems * elem_size,
        "layer_rows": layer_rows,
    }
    return kv_caches, stats


def bucket_ctx_to_kernel_blocks(num_blocks: int, block_size: int, kernel_block_size: int) -> int:
    """Return the attention kernel blocks that cover num_blocks bucketing blocks.

    Prompt buckets count context in block_size units and block tables address
    kernel blocks. Either can be the larger one: hybrid models split KV-manager
    blocks into smaller kernel blocks, but the 128-token bucketing unit can also
    sit under larger kernel blocks (e.g. 528 tokens). Convert through tokens.
    An integer block ratio is 0 in the second case, and a prefill chunk with
    context would then get no context blocks at all.
    """
    return cdiv(num_blocks * block_size, kernel_block_size)


_TYPE_CACHE: dict[str, dict[str, Any]] = {}

HPU_TORCH_DTYPE_TO_STR_DTYPE = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float8_e4m3fn: "fp8_e4m3"
}

shutdown_inc_called = False

# Warn once if a single modality's multimodal warmup will compile more than
# this many vision-tower graphs (one per item count per resolution). Wide
# VLLM_MULTIMODAL_RESOLUTIONS count ranges multiply the total quickly.
_MM_WARMUP_GRAPH_WARN_THRESHOLD = 25


def _raw_mm_processor_inputs(processor, modality, count, build_mm_items, seq_len, mm_options):
    """The processor's own dummy ProcessorInputs with its dummy items replaced by the raw warmup items.

    The prompt and any other field come from processor.get_dummy_inputs, so a processor that encodes its dummy text
    its own way (Kimi-K3 keeps every placeholder apart) gets a prompt it can match. Plain tokenizer.encode of the
    dummy text can merge adjacent placeholders into other tokens. The dummy media are dropped before
    build_mm_items() builds the raw items, so the two never coexist in host memory.
    """
    dummy = processor.get_dummy_inputs(seq_len=seq_len, mm_counts={modality: count}, mm_options=mm_options)
    dummy = replace(dummy, mm_data_items=MultiModalDataItems())
    return replace(dummy, mm_data_items=processor.info.parse_mm_data({modality: build_mm_items()}, validate=False))


@contextlib.contextmanager
def _override_platform_device_type(device_type: str):
    """Temporarily override current_platform.device_type to match load device.

    When load_config.device is set (e.g. "cpu" for INC quantization), the
    model loader uses ``torch.set_default_device(load_device)`` so implicit
    tensor creation goes to that device.  However, upstream vLLM code also
    creates tensors with explicit ``device=current_platform.device_type``
    (always "hpu").  The mix of CPU-default and HPU-explicit causes
    RuntimeError.  This context manager aligns both paths.
    """
    original = current_platform.device_type
    try:
        current_platform.device_type = device_type
        yield
    finally:
        current_platform.device_type = original


def _move_remaining_tensors_to_device(model: torch.nn.Module, device: str) -> None:
    """Move non-Parameter/non-buffer tensors left on the wrong device.

    ``nn.Module.to()`` only traverses ``_parameters``, ``_buffers`` and
    child ``_modules``.  Tensors stored as plain attributes or inside
    Python lists, tuples, or dicts (e.g. INC scale inverses, deepstack
    embeds, dynamic-KV-quant range scalars) are invisible to it.  This
    helper walks every module's ``__dict__`` and moves stray tensors
    in-place.
    """
    target_type = torch.device(device).type

    def _move_obj(obj):
        """Recursively move tensors in containers to the target device.

        Returns (new_obj, moved_count, changed).
        """
        if isinstance(obj, torch.nn.Module):
            return obj, 0, False
        if isinstance(obj, torch.nn.Parameter):
            return obj, 0, False
        if isinstance(obj, torch.Tensor):
            if obj.device.type != target_type:
                return obj.to(device), 1, True
            return obj, 0, False
        if isinstance(obj, list):
            moved_here = 0
            changed = False
            for i, item in enumerate(obj):
                new_item, cnt, item_changed = _move_obj(item)
                if item_changed:
                    obj[i] = new_item
                    changed = True
                moved_here += cnt
            return obj, moved_here, changed
        if isinstance(obj, tuple):
            moved_here = 0
            changed = False
            new_items = []
            for item in obj:
                new_item, cnt, item_changed = _move_obj(item)
                new_items.append(new_item)
                moved_here += cnt
                if item_changed:
                    changed = True
            if changed:
                return tuple(new_items), moved_here, True
            return obj, moved_here, False
        if isinstance(obj, dict):
            moved_here = 0
            changed = False
            for k, v in list(obj.items()):
                new_v, cnt, v_changed = _move_obj(v)
                if v_changed:
                    obj[k] = new_v
                    changed = True
                moved_here += cnt
            return obj, moved_here, changed
        return obj, 0, False

    # Internal nn.Module registry attributes that should never be touched.
    _SKIP_ATTRS = frozenset({
        "_parameters",
        "_buffers",
        "_modules",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
    })

    moved = 0
    for mod in model.modules():
        # Compute once per module; None if not an INC-patched module.
        scale_members = getattr(mod, "scale_members", None)
        for attr_name in list(mod.__dict__.keys()):
            # Skip PyTorch's internal registry dicts and registered
            # parameters, buffers, and child modules — all of these
            # are already handled by Module.to().
            if attr_name in _SKIP_ATTRS:
                continue
            if attr_name in mod._parameters or attr_name in mod._buffers or attr_name in mod._modules:
                continue
            # Skip INC FP8 scale tensors - they must remain on CPU
            # as H2D const tensors for runtime scale patching.
            if scale_members is not None and attr_name in scale_members:
                continue
            obj = mod.__dict__[attr_name]
            new_obj, cnt, changed = _move_obj(obj)
            if cnt:
                moved += cnt
            if changed:
                mod.__dict__[attr_name] = new_obj
    if moved:
        logger.info("Moved %d stray tensors to %s", moved, device)


def _model_has_moe_experts(model: torch.nn.Module) -> bool:
    """Return True if the model has any fused-MoE op with per-expert weight views.

    Only MoE models carry the ``moe_op`` (``VllmMixtureOfExpertsOpBase`` or the
    WNA16 ``VllmMixtureOfExpertsOpWNA16``) whose per-expert weight attributes are
    plain-tensor views that go stale after ``model.to(device)`` and must be
    rebound. Dense models (e.g. Llama-3.3-70B) have none, so the INC pre-stage
    ``model.to('hpu')`` + rebind is pure overhead for them -- and worse, it eagerly
    materializes the full (pre-quantization) weights on a single card, OOMing
    large dense models before ``convert()`` can shrink them.
    """
    from vllm_gaudi.extension.ops import (  # local to avoid circular import
        VllmMixtureOfExpertsOpBase, VllmMixtureOfExpertsOpWNA16)
    return any(
        isinstance(getattr(module, "moe_op", None), (VllmMixtureOfExpertsOpBase, VllmMixtureOfExpertsOpWNA16))
        for module in model.modules())


def _rebind_wna16_moe_expert_weights(model: torch.nn.Module) -> None:
    """Re-point WNA16 per-expert views at the parent layer's moved Parameters.

    ``VllmMixtureOfExpertsOpWNA16`` keeps per-expert packed weights, scales,
    zero points (and g_idx) as plain-attribute views into the layer's stacked
    ``w13_weight_packed`` / ``w13_weight_scale`` / ... Parameters, plus a
    ``_cached_int4`` tuple of the same views. After ``model.to(device)`` those
    views still alias the old storage; ``_move_remaining_tensors_to_device``
    would then copy every per-expert view (and the cache) separately, leaving
    two or three copies of the expert weights on the device. Rebinding first
    keeps one. A no-op when the views already alias the Parameters.
    """
    from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpWNA16  # local to avoid circular import
    rebound = 0
    for module in model.modules():
        moe_op = getattr(module, "moe_op", None)
        if isinstance(moe_op, VllmMixtureOfExpertsOpWNA16) and moe_op.expert_weights_stale(module):
            moe_op.bind_expert_weights(module)
            rebound += 1
    if rebound:
        logger.info("Rebound WNA16 MoE expert weights to the moved Parameters on %d ops", rebound)


def _rebind_moe_expert_weights(model: torch.nn.Module) -> None:
    """Re-derive MoeMatmul.weight slices from the parent layer's registered weights.

    MoeMatmul.weight is a plain tensor attribute (set via set_weight()) that
    holds a view/slice of the parent FusedMoE layer's w13_weight / w2_weight
    registered parameters.  After model.to(device), the registered params are
    on the new device but MoeMatmul.weight still points to the OLD device's
    storage, making it stale.  If the stray scan runs before rebinding, it
    would move these stale views independently, creating duplicate copies of
    the expert weights on the target device.

    Call this AFTER model.to(device) and BEFORE
    _move_remaining_tensors_to_device so that the stray scan finds all
    MoeMatmul.weight tensors already on the correct device and skips them.
    WNA16 ops keep their own attribute layout; see
    _rebind_wna16_moe_expert_weights.
    """
    from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpBase  # local to avoid circular import
    _rebind_wna16_moe_expert_weights(model)
    for module in model.modules():
        moe_op = getattr(module, "moe_op", None)
        if not isinstance(moe_op, VllmMixtureOfExpertsOpBase):
            continue
        n = moe_op.num_experts
        w13_weight = getattr(module, "w13_weight", None)
        w2_weight = getattr(module, "w2_weight", None)
        # Rebind per-expert weight views only when the parent contiguous
        # parameter is intact (non-empty, shape[0] matches expert count).
        # After _dedup_moe_op_weights() the param is emptied to
        # torch.empty(0, ...) and the real weights live as registered
        # Parameters inside moe_op (FP8 convert path); model.to() moves
        # those correctly so only the cache refresh below is needed.
        if (w13_weight is not None and w2_weight is not None and w13_weight.dim() > 0 and w13_weight.shape[0] == n
                and w2_weight.dim() > 0 and w2_weight.shape[0] == n):
            for i in range(n):
                moe_op.w13_list[i].set_weight(w13_weight[i])
                moe_op.w2_list[i].set_weight(w2_weight[i])
            w13_bias = getattr(module, "w13_bias", None)
            w2_bias = getattr(module, "w2_bias", None)
            if w13_bias is not None and w2_bias is not None:
                for i in range(n):
                    if hasattr(moe_op.w13_list[i], "set_bias"):
                        moe_op.w13_list[i].set_bias(w13_bias[i])
                    if hasattr(moe_op.w2_list[i], "set_bias"):
                        moe_op.w2_list[i].set_bias(w2_bias[i])
            # Rebuild cache only when we rebound the plain-attr views, because
            # model.to() → _apply() left the cache pointing at the old device's
            # storage.
            if hasattr(moe_op, "_cache_weight_lists"):
                moe_op._cache_weight_lists()


def _rebind_moe_op_weights_to_device(model: torch.nn.Module, device: str) -> None:
    """Rebind ``moe_op`` expert-weight views onto the moved on-device Parameters.

    ``nn.Module.to(device)`` moves only registered Parameters/buffers, so after
    INC's ``model.to('hpu')`` the ``w13_weight`` / ``w2_weight`` Parameters live
    on device while the ``moe_op`` per-expert ``MoeMatmul.weight`` attributes
    (plain-attribute *views* built during ``process_weights_after_loading``) and
    the ``_cached_w*_views`` tuples still point at the old host storage.

    If left alone, ``_move_remaining_tensors_to_device`` materializes each stale
    view as a *fresh* device allocation — one copy for the per-expert weights
    and another for the cached-view tuple — producing two extra full copies of
    every expert weight that starve the KV cache. (Upstream PR #41184 moved the
    weights onto a ``RoutedExperts`` child, changing the ``.to()`` traversal
    order so these views are no longer rebound automatically.)

    Re-slice each per-expert weight from the moved Parameter so it becomes a
    device view (single storage) and drop the stale caches so ``forward``
    rebuilds them lazily from the on-device weights. Only stale (off-device)
    views are rebound, so the FP8 convert path — where ``moe_op`` holds genuine
    freshly registered quantized Parameters — is left untouched.
    """
    target_type = torch.device(device).type
    rebound_ops = 0
    for module in model.modules():
        moe_op = getattr(module, "moe_op", None)
        if moe_op is None:
            continue
        touched = False
        for param_name, list_name in (("w13_weight", "w13_list"), ("w2_weight", "w2_list")):
            param = getattr(module, param_name, None)
            weight_list = getattr(moe_op, list_name, None)
            if not isinstance(param, torch.Tensor) or weight_list is None:
                continue
            if param.device.type != target_type:
                continue
            if param.dim() == 0 or param.shape[0] != len(weight_list):
                continue
            for expert_id, item in enumerate(weight_list):
                w = getattr(item, "weight", None)
                # Only rebind stale host-side views; on-device quantized
                # Parameters (FP8 convert path) are left as-is.
                if isinstance(w, torch.Tensor) and w.device.type != target_type:
                    item.weight = param.data[expert_id]
                    touched = True
        if touched:
            # Drop stale cached view tuples so forward() rebuilds them as views
            # of the rebound on-device weights instead of them being copied.
            for cache_attr in ("_cached_w13_views", "_cached_w2_views", "_cached_w13_bias_views",
                               "_cached_w2_bias_views"):
                if hasattr(moe_op, cache_attr):
                    setattr(moe_op, cache_attr, None)
            rebound_ops += 1
    if rebound_ops:
        logger.info("Rebound MoE expert weights to on-device views on %d ops", rebound_ops)


def _detach_moe_op_weights_to_independent(model: torch.nn.Module, device: str) -> None:
    """Give each ``moe_op`` expert weight independent storage before FP8 convert.

    After upstream PR #41184 every local expert lives inside a single contiguous
    ``w13_weight`` / ``w2_weight`` Parameter and the ``moe_op`` per-expert
    ``MoeMatmul.weight`` attributes are *slices* into it. A slice keeps the whole
    parent storage alive, so during INC's ``convert`` the full bf16 parent cannot
    be released as experts are quantized — bf16 (full) and the growing fp8 copies
    coexist and OOM on large EP models (e.g. Llama-4 Maverick TP8/EP8).

    Restore the pre-#41184 layout: replace each slice with an independent clone
    and drop the contiguous parent. INC then frees each bf16 expert as soon as it
    produces its fp8 replacement (incremental, never full bf16 + full fp8). Work
    one layer at a time and free the parent immediately so the transient overhead
    is bounded to a single layer rather than a second full model copy.
    """
    target_type = torch.device(device).type
    detached_ops = 0
    for module in model.modules():
        moe_op = getattr(module, "moe_op", None)
        if moe_op is None:
            continue
        touched = False
        for param_name, list_name in (("w13_weight", "w13_list"), ("w2_weight", "w2_list")):
            param = getattr(module, param_name, None)
            weight_list = getattr(moe_op, list_name, None)
            if not isinstance(param, torch.Tensor) or weight_list is None:
                continue
            if param.device.type != target_type:
                continue
            if param.dim() == 0 or param.shape[0] != len(weight_list):
                continue
            for expert_id, item in enumerate(weight_list):
                w = getattr(item, "weight", None)
                if isinstance(w, torch.Tensor):
                    # Clone breaks the slice->parent storage link so the parent
                    # can be freed; the clone owns its own storage.
                    item.weight = param.data[expert_id].clone()
                    touched = True
            # Drop the contiguous parent; with every slice now independent its
            # storage refcount hits zero and the bf16 block is released.
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        if touched:
            for cache_attr in ("_cached_w13_views", "_cached_w2_views", "_cached_w13_bias_views",
                               "_cached_w2_bias_views"):
                if hasattr(moe_op, cache_attr):
                    setattr(moe_op, cache_attr, None)
            detached_ops += 1
            htorch.core.mark_step()
    if detached_ops:
        logger.info("Detached MoE expert weights to independent storage on %d ops", detached_ops)


def _dedup_moe_op_weights(model: torch.nn.Module) -> None:
    """Release the dead duplicate device copy of MoE expert weights after INC.

    For FP8 MoE, INC's ``fp8_quant`` conversion re-registers each per-expert
    weight as a fresh (transposed, contiguous) Parameter inside the patched
    ``moe_op`` (copy B). The original ``w13_weight`` / ``w2_weight`` Parameter
    (copy A) is then dead — the forward runs entirely through ``moe_op`` — yet
    it is still moved to device, doubling expert-weight memory and starving the
    KV cache.

    Free copy A only when every expert weight is accounted for in ``moe_op`` and
    none of them share storage with the Parameter (i.e. INC made a genuine
    second copy). It is a no-op when the op still aliases the Parameter
    (non-INC / measure path), detected via storage identity.
    """

    def _storage_id(t: torch.Tensor) -> int:
        try:
            return t.untyped_storage().data_ptr()
        except Exception:
            return t.data_ptr()

    for module in model.modules():
        moe_op = getattr(module, "moe_op", None)
        if moe_op is None:
            continue
        for param_name, list_name in (("w13_weight", "w13_list"), ("w2_weight", "w2_list")):
            param = getattr(module, param_name, None)
            weight_list = getattr(moe_op, list_name, None)
            if not isinstance(param, torch.Tensor) or weight_list is None:
                continue
            if param.dim() == 0 or param.shape[0] != len(weight_list):
                continue
            op_storages = set()
            op_tensors = 0
            for item in weight_list:
                w = getattr(item, "weight", None)
                if isinstance(w, torch.Tensor):
                    op_tensors += 1
                    op_storages.add(_storage_id(w))
            if op_tensors != len(weight_list):
                continue
            if _storage_id(param) in op_storages:
                continue
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)


class BucketingFailedException(Exception):
    pass


# Wrapper for ModelRunnerOutput to support overlapped execution.
class AsyncHPUModelRunnerOutput(AsyncModelRunnerOutput):

    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampled_token_ids: torch.Tensor,
        invalid_req_indices: list[int],
        async_output_copy_stream: torch.hpu.Stream,
        on_output: Optional[Callable[[list[list[int]], Optional[list[int]]], None]] = None,
        resume_valid: Optional[torch.Tensor] = None,
    ):
        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        # Called by get_output with the valid token ids of every row, and per
        # row the accepted count its mamba state resumes with, if given (prefix
        # caching, see HPUModelRunner._mamba_spec_boundary_plan).
        self._on_output = on_output
        self._resume_valid = resume_valid

        # Keep a reference to the device tensor to avoid it being
        # deallocated until we finish copying it to the host.
        self._sampled_token_ids = sampled_token_ids

        self._async_copy_ready_event = torch.hpu.Event()
        default_stream = torch.hpu.current_stream()
        with torch.hpu.stream(async_output_copy_stream):
            async_output_copy_stream.wait_stream(default_stream)
            self._sampled_token_ids_cpu = self._sampled_token_ids.to('cpu', non_blocking=True)
            self._resume_valid_cpu = None if resume_valid is None else resume_valid.to('cpu', non_blocking=True)
            self._async_copy_ready_event.record()

    def get_output(self) -> ModelRunnerOutput:
        """Copy the device tensors to the host and return a ModelRunnerOutput.

        This function blocks until the copy is finished.
        Note: logprobs are already handled synchronously and stored in
        model_runner_output.logprobs before this wrapper is created.
        """

        # Release the device tensor once the copy has completed
        self._async_copy_ready_event.synchronize()

        # Rows of speculative decoding steps end with -1 placeholders.
        valid_sampled_token_ids = [[t for t in row if t != PLACEHOLDER_TOKEN_ID]
                                   for row in self._sampled_token_ids_cpu.tolist()]
        del self._sampled_token_ids
        for i in self._invalid_req_indices:
            if i < len(valid_sampled_token_ids):
                valid_sampled_token_ids[i].clear()
        if self._on_output is not None:
            resume = None if self._resume_valid_cpu is None else self._resume_valid_cpu.tolist()
            self._on_output(valid_sampled_token_ids, resume)
        self._resume_valid = None

        output = self._model_runner_output
        output.sampled_token_ids[:len(valid_sampled_token_ids)] = valid_sampled_token_ids
        return output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Return the step's KV connector output, salvaged when get_output() fails."""
        return self._model_runner_output.kv_connector_output


@dataclass
class PromptDecodeInfo:
    prompt_req_ids: list[str]
    decode_req_ids: list[str]
    prompt_scheduled_tokens: list[int]


@dataclass
class PromptData:
    input_tokens: torch.Tensor
    input_positions: torch.Tensor
    attn_metadata: HPUAttentionMetadataV1


@dataclass
class DecodeData:
    input_tokens: Optional[torch.Tensor] = None
    input_positions: Optional[torch.Tensor] = None
    attn_metadata: Optional[HPUAttentionMetadataV1] = None


empty_list: Callable[[], list] = lambda: field(default_factory=list)


@dataclass
class BatchContents:
    req_ids: list[str] = empty_list()
    token_ids: list[list[int]] = empty_list()
    context_lens: list[int] = empty_list()
    prompt_lens: list[int] = empty_list()
    blocks: list[list[int]] = empty_list()
    sliding_blocks: list[list[int]] = empty_list()
    # Multiple sliding KV cache groups: per request, the retained window rows
    # of EACH sliding group's own table, aligned with _get_sliding_window_
    # group_ids(). Empty when there is at most one sliding group.
    sliding_blocks_by_group: list[list[list[int]]] = empty_list()
    logits_positions: list[list[int]] = empty_list()

    def get_num_tokens(self):
        return [len(t) for t in self.token_ids]

    def clone(self):
        return BatchContents(req_ids=self.req_ids.copy(),
                             token_ids=[t.copy() for t in self.token_ids],
                             context_lens=self.context_lens.copy(),
                             blocks=[b.copy() for b in self.blocks],
                             sliding_blocks=[b.copy() for b in self.sliding_blocks],
                             sliding_blocks_by_group=[[r.copy() for r in b] for b in self.sliding_blocks_by_group],
                             logits_positions=[lp.copy() for lp in self.logits_positions])


# TODO(kzawora): remove this
@dataclass
class PrefillInputData:
    request_ids: list = empty_list()
    prompt_lens: list = empty_list()
    token_ids: list = empty_list()
    position_ids: list = empty_list()
    attn_metadata: list = empty_list()
    logits_indices: list = empty_list()
    logits_requests: list = empty_list()


# TODO(kzawora): remove this
@dataclass
class DecodeInputData:
    num_decodes: int
    token_ids: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None
    attn_metadata: Optional[HPUAttentionMetadataV1] = None
    logits_indices: Optional[torch.Tensor] = None
    spec_decode_metadata: Optional[SpecDecodeMetadata] = None


def bool_helper(value):
    value = value.lower()
    return value in ("y", "yes", "t", "true", "on", "1")


Mergeable: TypeAlias = Union[BatchContents, PrefillInputData]


def shallow_tuple(obj: Mergeable) -> tuple:
    """Returns a shallow tuple with dataclass field values"""
    # Unfortunately dataclasses.astuple deepcopies the data
    # se we can't use it
    return tuple(getattr(obj, field.name) for field in fields(obj))


def merge_contents(lhs: Mergeable, *rhs: Mergeable):
    """Extends all internal lists of a dataclass with """
    """values from given objects"""
    lhs_type = type(lhs)
    lhs_tuple = shallow_tuple(lhs)
    for other in rhs:
        assert lhs_type is type(other), \
            'Only objects of the same type can be merged'
        for dst, src in zip(lhs_tuple, shallow_tuple(other)):
            dst.extend(src)


def flatten(in_list):
    """Return a flattened representation of a list"""
    return list(itertools.chain(*in_list))


def gather_list(input, indices, v):
    """Gather values from input using indices"""
    return [input[i] if i is not None else v for i in indices]


def ensure_multi_token_decodes_last(b: InputBatch, scheduled_tokens: Mapping[str, int]) -> None:
    """Within the decode region, sort single-token decodes before multi-token ones.

    When spec-decode is not configured, resumed/catch-up decode requests with
    many scheduled tokens (e.g. from KV offloading requeue) must be processed
    via the prefill path to avoid bucket overflow in get_habana_paged_attn_buffers.
    Moving them to the end of the decode region lets _get_prompts_and_decodes
    route them to the prefill batch where the large scheduled-token count is
    handled correctly.

    After _ensure_decodes_first the layout is: [decodes ... | prompts ...]
    This function produces:                    [1-tok decodes | multi-tok decodes | prompts]
    """
    num_reqs = b.num_reqs
    decode_end = num_reqs
    for i in range(num_reqs):
        if b.num_computed_tokens_cpu[i] < b.num_prompt_tokens[i]:
            decode_end = i
            break
    write_pos = 0
    for read_pos in range(decode_end):
        req_id = b.req_ids[read_pos]
        if scheduled_tokens.get(req_id, 1) == 1:
            if read_pos != write_pos:
                b.swap_states(write_pos, read_pos)
            write_pos += 1


def sort_prompts_by_context(b: InputBatch, first_prompt: int) -> None:
    """Sort the prompt rows [first_prompt, num_reqs) by num_computed_tokens, ascending and stable.

    The scheduler caches a request's blocks when it schedules them, so a request
    scheduled later in the same step can get prefix-cache hits on blocks that
    another request only computes in this step. Prompts run as separate forwards
    in row order, so the reader must come after the writer. A reader's hits cover
    a block the writer has not computed yet, so its num_computed_tokens is always
    larger than the writer's, and sorting on it puts every writer first.
    """
    num_reqs = b.num_reqs
    if num_reqs - first_prompt < 2:
        return
    order = sorted(range(first_prompt, num_reqs), key=lambda i: int(b.num_computed_tokens_cpu[i]))
    target_req_ids = [b.req_ids[i] for i in order]
    for i, req_id in enumerate(target_req_ids, start=first_prompt):
        j = b.req_id_to_index[req_id]
        if j != i:
            b.swap_states(i, j)


def get_target_layer_suffix_list(model_type) -> list[str]:
    # This sets the suffix for the hidden layer name, which is controlled by
    # VLLM_CONFIG_HIDDEN_LAYERS. The default suffix is "DecoderLayer," which is
    # applicable for most language models such as LLaMA, Qwen, and BART. If the
    # model's decoder layer name differs from the default, it will need to
    # be specified here.
    decoder_layer_table = {
        "gpt_bigcode": "BigCodeBlock",
    }

    return [decoder_layer_table.get(model_type, "DecoderLayer"), "EncoderLayer", "BertLayer"]


def modify_model_layers(module: torch.nn.Module, suffix_list: list[str], n=1, counter=None):
    """Currently add mark_step at the end of specified layers.
    """

    def forward_hook(module, args, output):
        htorch.core.mark_step()
        return output

    if counter is None:
        counter = [0]

    for child_name, child_module in module.named_children():
        if any(child_module.__class__.__name__.endswith(layer) for layer in suffix_list):
            counter[0] += 1
            if counter[0] % n == 0:
                child_module.register_forward_hook(forward_hook)
        else:
            modify_model_layers(child_module, suffix_list, n, counter)


def is_mm_optimized(model):
    return 'Gemma3ForConditionalGeneration' in str(type(model.model)) \
        if hasattr(model, 'model') else \
        'Gemma3ForConditionalGeneration' in str(type(model))


def patch_llama4_get_attn_scale(model):

    config = getattr(model, "config", None)
    if not config:
        return

    is_llama4 = (getattr(config, "model_type", "") == "llama4") or \
                ("llama4" in type(model).__name__.lower())
    if not is_llama4:
        return

    text_config = getattr(config, "text_config", config)
    use_qk_norm = getattr(text_config, "use_qk_norm", False)

    layers_container = getattr(model, "language_model", model)
    internal_model = getattr(layers_container, "model", layers_container)
    layers = getattr(internal_model, "layers", [])

    for layer in layers:
        if "Llama4Attention" not in type(layer.self_attn).__name__:
            continue

        attn = layer.self_attn

        def _get_attn_scale_for_hpu(self, positions):
            if use_qk_norm:
                positions = positions.flatten()
            floor = torch.floor((positions + 1.0) / self.floor_scale)
            attn_scale = torch.log(floor + 1.0) * self.attn_scale + 1.0

            return attn_scale.unsqueeze(-1)

        attn._get_attn_scale = types.MethodType(_get_attn_scale_for_hpu, attn)


def maybe_set_mamba_kv_cache_groups_ids(model, kv_cache_config: KVCacheConfig):
    if isinstance(model, HpuModelAdapter):
        model = model.model

    mamba_like_arch = [
        "GraniteMoeHybridForCausalLM", "Qwen3_5MoeForConditionalGeneration", "Qwen3_5ForConditionalGeneration",
        "Qwen3NextForCausalLM", "NemotronHForCausalLM"
    ]
    if not any(arch in getattr(model.config, 'architectures', []) for arch in mamba_like_arch):
        return
    mamba_like_layer = ['.mixer', '.linear_attn']

    def _get_decoder_layer_by_idx(model_obj, idx: int):
        # Qwen3.5 multimodal path: model.language_model.model.layers
        if hasattr(model_obj, "language_model") and hasattr(model_obj.language_model, "model"):
            layers = getattr(model_obj.language_model.model, "layers", None)
            if layers is not None:
                return layers[idx]
        # Text-only path: model.model.layers
        if hasattr(model_obj, "model"):
            layers = getattr(model_obj.model, "layers", None)
            if layers is not None:
                return layers[idx]
        return None

    # Iterate through all KV cache groups
    for group_idx, kv_group in enumerate(kv_cache_config.kv_cache_groups):
        # kv_group.layer_names contains strings like "model.layers.5.mixer"
        for layer_name in kv_group.layer_names:
            # Extract layer index from name (e.g., "model.layers.5.mixer" -> 5)
            if not any(pattern in layer_name for pattern in mamba_like_layer):
                continue
            # Access the actual layer
            if '.mixer' in layer_name:
                # Only the mamba state cache registers under a name ending in
                # ".mixer". Nemotron-H nests attention under the same attribute
                # ("model.layers.N.mixer.attn"), which must be skipped here (it
                # would also break the int(parts[-2]) index parsing).
                if not layer_name.endswith('.mixer'):
                    continue
                layer_idx = int(layer_name.split('.')[-2])  # "...layers.5.mixer" -> 5
                layer = _get_decoder_layer_by_idx(model, layer_idx)
                # The Mamba block is exposed as ".mamba" (Granite) or ".mixer"
                # (Nemotron-H) depending on the model.
                mamba_mixer = getattr(layer, 'mamba', None)
                if mamba_mixer is None:
                    mamba_mixer = getattr(layer, 'mixer', None)
                if mamba_mixer is not None:
                    # A 0-dim tensor, not a Python int, as in the linear_attn
                    # branch below: dynamo specializes on int VALUES, so with N
                    # mamba cache groups every compiled graph containing a mamba
                    # layer was compiled N times per shape. Consumers MUST index
                    # with index_select (see _select_cache_group in
                    # hpu_mamba_mixer2): t[idx] with a 0-dim tensor makes dynamo
                    # call .item(), which breaks the graph. Placed on the
                    # mixer's own (model) device, the same device as the
                    # per-group index tensors it selects from.
                    mamba_mixer.cache_group_idx = torch.tensor(group_idx,
                                                               dtype=torch.long,
                                                               device=next(mamba_mixer.parameters()).device)
            elif 'linear_attn' in layer_name:
                layer_idx = int(layer_name.split('.')[-2])
                layer = _get_decoder_layer_by_idx(model, layer_idx)
                if layer is not None and hasattr(layer, "linear_attn"):
                    layer.linear_attn.cache_group_idx = torch.tensor(group_idx, dtype=torch.long, device="hpu")


def maybe_tag_kda_cache_groups(model, kv_cache_config: KVCacheConfig):
    """Tell every Kimi-K3 KDA layer which KV cache group (row of load_indices_tensor) holds its state.

    Resolved from the layer prefix, i.e. the key the layer registered in the static forward context, which is also
    the name used in ``kv_cache_groups[i].layer_names`` - no module path / name pattern matching.
    """
    if isinstance(model, HpuModelAdapter):
        model = model.model
    tagged, untagged, unmatched = tag_kda_cache_groups(model.named_modules(), kv_cache_config.kv_cache_groups,
                                                       is_mamba_group,
                                                       lambda gid: torch.tensor(gid, dtype=torch.long, device="hpu"))
    if not (tagged or untagged):
        return
    logger.debug("KDA cache groups: tagged %d layers (per group: %s)", sum(tagged.values()),
                 dict(sorted(tagged.items())))
    if untagged:
        logger.warning("KDA modules without a mamba cache group (%d): %s", len(untagged), untagged[:8])
    if unmatched:
        logger.warning("Mamba cache group layers without a KDA module (%d): %s", len(unmatched), unmatched[:8])


def maybe_set_chunked_attention_layers(model_runner):
    if hasattr(model_runner.model, 'config') and \
        hasattr(model_runner.model.config, 'text_config') and \
        hasattr(model_runner.model.config.text_config, 'attention_chunk_size') and \
        model_runner.model.config.text_config.attention_chunk_size:
        model_runner.model_has_chunked_attention = True
        try:
            for layer in model_runner.model.language_model.model.layers:
                if "ChunkedLocalAttention" in layer.self_attn.attn.get_attn_backend().__name__:
                    layer.self_attn.attn.impl.is_chunked_attention = True
        except Exception as e:
            logger.warning("Failed to set chunked attention flag: %s", type(e).__name__)


def _init_mamba_split_weights(model):
    """Eagerly split in_proj weights for HPUMambaMixer2 layers.

    _init_split_weights() clones weight slices so F.linear sees
    independent contiguous tensors.  This MUST happen before warmup
    because PT_COMPILE_ONLY_MODE compiles recipes without executing
    them, so .clone() would produce uninitialised tensors if called
    during warmup.
    """
    from vllm_gaudi.ops.hpu_mamba_mixer2 import HPUMambaMixer2
    for module in model.modules():
        if isinstance(module, HPUMambaMixer2) and not module._split_weights_ready:
            module._init_split_weights()


# Per-grid caches that vision towers fill with device tensors: Qwen2.5-VL get_rope_by_thw caches rotary cos/sin
# sliced from the device table. Qwen3-VL's _rot_pos_ids_cache is built on the host and stays valid.
_VISION_GRID_CACHES = ("_rope_by_thw_cache", )


def _clear_vision_grid_caches(model: torch.nn.Module) -> None:
    """Empty the per-grid caches that a multimodal warmup filled in PT_COMPILE_ONLY_MODE.

    That mode compiles recipes without executing them, so the cached tensors stay uninitialized, and a request whose
    grid was warmed would reuse them.
    """
    for module in model.modules():
        for name in _VISION_GRID_CACHES:
            cache = getattr(module, name, None)
            if cache is not None:
                cache.clear()


def apply_model_specific_patches(model_runner):
    """The function applies model-specific monkey patches."""
    maybe_set_chunked_attention_layers(model_runner)
    patch_llama4_get_attn_scale(model_runner.model)
    _init_mamba_split_weights(model_runner.model)
    from vllm_gaudi.models.llama4 import (apply_hpu_llama4_post_load_patches, is_hpu_llama4_model)
    from vllm_gaudi.models.qwen3_next import apply_hpu_qwen3_residual_fix

    is_llama4 = is_hpu_llama4_model(model_runner.model)
    model_type = getattr(model_runner.vllm_config.model_config.hf_config, "model_type", "")
    is_qwen_moe = model_type in ("qwen3_moe", "qwen3_5", "qwen3_5_text", "qwen3_5_moe")
    is_gemma4 = model_type in ("gemma4", )
    # Kimi-K3 mixes dense/MoE feed-forward layers and MLA/KDA attention layers.
    is_kimi_k3 = is_kimi_k3_model_config(model_runner.vllm_config.model_config)

    model_runner._has_heterogeneous_layers = is_llama4 or is_qwen_moe or is_gemma4 or is_kimi_k3
    if is_llama4:
        apply_hpu_llama4_post_load_patches(model_runner.model)
    if is_qwen_moe:
        apply_hpu_qwen3_residual_fix(model_runner.model)
    if is_kimi_k3:
        # Runs in every worker that owns the model, unlike the plugin hooks in patches.py.
        from vllm_gaudi.ops.hpu_fused_moe import install_inline_moe_forward_entry, prime_moe_runners_for_compile
        install_inline_moe_forward_entry(model_runner.model)
        prime_moe_runners_for_compile(model_runner.model)


def compute_prefix_caching_block_indices(num_reqs: int, num_computed_tokens, num_scheduled_tokens,
                                         mamba_block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    num_computed_tokens = torch.tensor(num_computed_tokens, dtype=torch.int32)
    num_scheduled_tokens = torch.tensor(num_scheduled_tokens, dtype=torch.int32)

    if num_computed_tokens.numel() > num_reqs:
        num_computed_tokens = num_computed_tokens[:num_reqs]
    if num_scheduled_tokens.numel() > num_reqs:
        num_scheduled_tokens = num_scheduled_tokens[:num_reqs]

    # Block index of the last computed token
    block_idx_last_computed_token = cdiv(num_computed_tokens, mamba_block_size) - 1
    # which is <= block index for the first scheduled token
    block_idx_first_scheduled_token = (cdiv(num_computed_tokens + 1, mamba_block_size) - 1)
    # which is <= block index of the last scheduled token
    block_idx_last_scheduled_token = (cdiv(num_computed_tokens + num_scheduled_tokens, mamba_block_size) - 1)
    # -1 in case it's non-computed and causes later issues with indexing
    block_idx_last_computed_token = torch.clamp(block_idx_last_computed_token, min=0)
    # -1 in the case we have a padded request (0 seq-len)
    block_idx_last_scheduled_token = torch.clamp(block_idx_last_scheduled_token, min=0)

    return (
        block_idx_last_computed_token,
        block_idx_first_scheduled_token,
        block_idx_last_scheduled_token,
    )


def assert_output_rows(req_ids: list[str], num_rows: int, batch_req_ids: Optional[list[str]] = None) -> None:
    """Check that ModelRunnerOutput rows line up with ``req_ids``.

    vLLM maps output row i to ``req_ids[i]`` (``req_id_to_index`` was removed in aac1b2a4f3), so a mismatch would
    hand one request's tokens to another. CPU list compare only, no device sync.

    Args:
        req_ids: the output's request ids.
        num_rows: number of per-request rows in the output.
        batch_req_ids: if given, the persistent batch order the rows were built in.
    """
    assert num_rows == len(req_ids), f"{num_rows} output rows for {len(req_ids)} requests"
    assert batch_req_ids is None or req_ids == batch_req_ids[:len(req_ids)], (
        f"output order {req_ids} differs from batch order {batch_req_ids}")


class HpuKVConnectorModelRunnerMixin:

    def __init__(self):
        super().__init__()

    @staticmethod
    def maybe_setup_kv_connector(scheduler_output: "SchedulerOutput"):
        # Update KVConnector with the KVConnector metadata forward().
        if has_kv_transfer_group():
            kv_connector = get_kv_transfer_group()
            assert isinstance(kv_connector, KVConnectorBase)
            assert scheduler_output.kv_connector_metadata is not None
            # Finish async saves from blocks this step reuses before the forward overwrites them.
            kv_connector.handle_preemptions(scheduler_output.kv_connector_metadata)
            kv_connector.bind_connector_metadata(scheduler_output.kv_connector_metadata)

            # Background KV cache transfers happen here.
            # These transfers are designed to be async and the requests
            # involved may be disjoint from the running requests.
            # Do this here to save a collective_rpc.
            kv_connector.start_load_kv(get_forward_context())

    @staticmethod
    def maybe_wait_for_kv_save() -> None:
        if has_kv_transfer_group():
            get_kv_transfer_group().wait_for_save()

    @staticmethod
    def get_finished_kv_transfers(scheduler_output: "SchedulerOutput", ) -> tuple[set[str] | None, set[str] | None]:
        if has_kv_transfer_group():
            return get_kv_transfer_group().get_finished(scheduler_output.finished_req_ids)
        return None, None

    @staticmethod
    def get_kv_load_errors() -> set[int]:
        """Blocks the connector failed to load; the scheduler applies kv_load_failure_policy to their requests."""
        if has_kv_transfer_group():
            return get_kv_transfer_group().get_block_ids_with_load_errors()
        return set()


class HpuModelAdapter(torch.nn.Module, HpuKVConnectorModelRunnerMixin):

    def __init__(self, model, vllm_config):
        super().__init__()
        self.model = model
        self.recompute_cos_sin = os.getenv('VLLM_COS_SIN_RECOMPUTE', 'false').lower() in ['1', 'true']
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.dtype = vllm_config.model_config.dtype
        self._rotary_embed_module = self._get_rotary_embedding_module(self.model)
        self._rotary_prepare_cos_sin = self._get_prepare_cos_sin()
        self.flatten_input = get_config().flatten_input
        self.is_mm_optimized = is_mm_optimized(self.model)
        self.sliding_window = vllm_config.model_config.get_sliding_window()
        self.interleaved_sliding_window = (is_interleaved(vllm_config.model_config.hf_text_config)
                                           and self.sliding_window)
        self.metadata_processor = HPUAttentionMetadataProcessor(vllm_config)

        # for DP
        self.dummy_num_input_tokens = -1
        self.num_tokens_across_dp = [self.dummy_num_input_tokens] * self.vllm_config.parallel_config.data_parallel_size
        self.dummy_num_tokens_across_dp_cpu = torch.tensor(self.num_tokens_across_dp, device='cpu', dtype=torch.int32)

        # Vision embedding can be also wrapped in HPU graph once all the dynamic shape is removed.
        # Performance can be greatly improved.
        if htorch.utils.internal.is_lazy() and \
           vllm_config.model_config.supports_multimodal_inputs and self.is_mm_optimized:
            if hasattr(self.model, 'vision_tower'):
                self.model.vision_tower = htorch.hpu.wrap_in_hpu_graph(self.model.vision_tower,
                                                                       disable_tensor_cache=False)
            if hasattr(self.model, 'multi_modal_projector'):
                self.model.multi_modal_projector = \
                        htorch.hpu.wrap_in_hpu_graph( \
                        self.model.multi_modal_projector, \
                        disable_tensor_cache=True)

        self.pooling_model = vllm_config.model_config.pooler_config is not None

    def _get_rotary_embedding_module(self, model: torch.nn.Module):
        """
        Dynamically get the RotaryEmbedding layer in the model.
        This function will recursively search through the module
        hierarchy to find and return a RotaryEmbedding layer.
        If no such layer is found, it returns None.
        """
        if model is None:
            return None

        if model.__class__.__name__.endswith("RotaryEmbedding"):
            return model

        if hasattr(model, 'children'):
            for child in model.children():
                result = self._get_rotary_embedding_module(child)
                if result is not None:
                    return result
        return None

    def _get_prepare_cos_sin(self):
        if self._rotary_embed_module is not None and hasattr(self._rotary_embed_module, 'prepare_cos_sin'):
            return self._rotary_embed_module.prepare_cos_sin
        return None

    def _reset_rotary_cos_sin(self):
        if hasattr(self._rotary_embed_module, "cos"):
            delattr(self._rotary_embed_module, "cos")
        if hasattr(self._rotary_embed_module, "sin"):
            delattr(self._rotary_embed_module, "sin")

    def forward(self, *args, **kwargs):
        # TODO(kzawora): something goes VERY WRONG when operating on
        # kwargs['attn_metadata'].slot_mapping, compared to untrimmed metadata
        kwargs = kwargs.copy()
        #        selected_token_indices = kwargs.pop('selected_token_indices')
        if 'lora_mask' in kwargs:
            lora_mask = kwargs['lora_mask']
            LoraMask.setLoraMask(lora_mask)
            kwargs.pop('lora_mask')
        if 'warmup_mode' in kwargs:
            kwargs.pop('warmup_mode')
        input_ids = kwargs['input_ids']
        model_has_chunked_attention = kwargs.pop('model_has_chunked_attention', False)
        if 'attn_metadata' in kwargs and not self.pooling_model:
            kwargs['attn_metadata'] = self.metadata_processor.process_metadata(kwargs['attn_metadata'],
                                                                               input_ids.size(0), input_ids.size(1),
                                                                               input_ids.device, self.dtype,
                                                                               model_has_chunked_attention)
        # Avoid 0/1 size specialization on block_list dim 0 for MoE models.
        # Must be outside compiled regions — mark_unbacked is a forbidden callable.
        if self.flatten_input:
            attn_md = kwargs.get('attn_metadata')
            if (attn_md is not None and getattr(attn_md, 'is_prompt', False)
                    and getattr(attn_md, 'block_list', None) is not None):
                _mark_unbacked_dim0(attn_md.block_list)
        if self._rotary_prepare_cos_sin is not None:
            self._rotary_prepare_cos_sin(kwargs['positions'], recompute_cos_sin=self.recompute_cos_sin)
        attn_meta = kwargs.pop('attn_metadata', None)
        if 'kv_caches' in kwargs:
            kwargs.pop('kv_caches')

        # If multimodal inputs, update kwargs
        model_mm_kwargs = kwargs.pop('model_mm_kwargs', None)
        if model_mm_kwargs is not None:
            kwargs.update(model_mm_kwargs)

        num_real_tokens = input_ids.size(0) if self.pooling_model \
            else input_ids.size(0) * input_ids.size(1)
        if self.flatten_input:
            kwargs['input_ids'] = input_ids.view(-1)
            # Speculative drafters (e.g. NemotronHMTP) also take the target
            # hidden states, which the proposer passes as [batch, seq, hidden].
            hidden_states = kwargs.get('hidden_states')
            if hidden_states is not None and hidden_states.dim() > 2:
                kwargs['hidden_states'] = hidden_states.reshape(-1, hidden_states.shape[-1])
        # here num_tokens and num_tokens_across_dp are dummy values which are
        # used to skip sync in forward_context between DP ranks
        with set_forward_context(attn_meta,
                                 self.vllm_config,
                                 num_tokens=self.dummy_num_input_tokens,
                                 num_tokens_across_dp=self.dummy_num_tokens_across_dp_cpu), set_hpu_dp_metadata(
                                     self.vllm_config, num_real_tokens):
            hidden_states = self.model(*args, **kwargs)
            if self._rotary_prepare_cos_sin is not None:
                self._reset_rotary_cos_sin()
        return hidden_states

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, is_multimodal=False):
        return self.model.embed_input_ids(input_ids=input_ids,
                                          multimodal_embeddings=multimodal_embeddings,
                                          is_multimodal=is_multimodal)

    def embed_multimodal(self, **batched_mm_inputs):
        return self.model.embed_multimodal(**batched_mm_inputs)

    def compute_logits(self, *args, **kwargs):
        return self.model.compute_logits(*args, **kwargs)

    def make_empty_intermediate_tensors(self, *args, **kwargs):
        return self.model.make_empty_intermediate_tensors(*args, **kwargs)

    # def sample(self, *args, **kwargs):
    #    return self.sampler(*args, **kwargs)

    def generate_proposals(self, *args, **kwargs):
        return self.model.generate_proposals(*args, **kwargs)

    # sampler property will be used by spec_decode_worker
    # don't rename
    # @property
    # def sampler(self):
    #    return self.model.sampler


@torch.compiler.disable
def _mark_unbacked_dim0(tensor: torch.Tensor):
    torch._dynamo.decorators.mark_unbacked(tensor, 0)


def _maybe_wrap_in_hpu_graph(*args, **kwargs):
    return htorch.hpu.wrap_in_hpu_graph(HpuModelAdapter(
        *args, **kwargs), disable_tensor_cache=True) if htorch.utils.internal.is_lazy() else HpuModelAdapter(
            *args, **kwargs)


def subtuple(obj: object, typename: str, to_copy: list[str], to_override: Optional[dict[str, object]] = None):
    if obj is None:
        return None
    if to_override is None:
        to_override = {}
    fields = set(to_copy) | set(to_override.keys())
    if type(obj) is dict:
        values = {key: obj[key] for key in fields if key in obj}
    else:
        values = {f: to_override.get(f, getattr(obj, f)) for f in fields}
    if typename not in _TYPE_CACHE:
        _TYPE_CACHE[typename] = {'type': collections.namedtuple(typename, ' '.join(fields)), 'fields': fields}
    return _TYPE_CACHE[typename]['type'](**values)  # type: ignore


def custom_tuple_replace(obj: object, typename: str, **to_override):
    # Torch compile dynamo doesn't support calling any named tuple
    # dynamic methods other than len and get_attr. This function is
    # a torch.compile friendly version of tuple._replace

    cached_type = _TYPE_CACHE[typename]['type']
    fields = _TYPE_CACHE[typename]['fields']
    values = {
        field: getattr(obj, field)
        for field in fields  # type: ignore
    }
    values.update(to_override)
    return cached_type(**values)  # type: ignore


def trim_attn_metadata(metadata: HPUAttentionMetadataV1) -> object:
    # NOTE(kzawora): To anyone working on this in the future:
    # Trimming metadata is required when using HPUGraphs.
    # Attention metadata is going to be hashed by PT bridge, and
    # appropriate HPUGraphs will be matched based on all inputs' hash.

    # Before you put more keys in here, make sure you know their
    # value type and make sure you know how it's going to be hashed.
    # You can find that information in input_hash function
    # in habana_frameworks/torch/hpu/graphs.py. You can also hash
    # it manually with torch.hpu.graphs.input_hash(attention_metadata)

    # If you use primitive types here - they will get hashed based
    # on their value. You *will* get lots of excessive graph captures
    # (and an OOM eventually) if you decide to put something like
    # seq_len int here.
    # If you absolutely need a scalar, put it in a tensor. Tensors
    # get hashed using their metadata, not their values:
    # input_hash(torch.tensor(123)) == input_hash(torch.tensor(321))
    # input_hash(123) != input_hash(321)
    # input_hash("abc") != input_hash("cba")
    attention_metadata = subtuple(metadata, 'TrimmedAttentionMetadata', [
        'attn_bias', 'seq_lens_tensor', 'context_lens_tensor', 'block_list', 'block_mapping', 'block_usage',
        'slot_mapping', 'is_prompt', 'block_size', 'block_groups', 'window_block_list', 'window_slot_mapping',
        'window_slot_mapping_by_group', 'window_block_list_by_group', 'window_block_mapping', 'window_block_usage',
        'window_block_groups', 'window_attn_bias', 'chunked_block_mapping', 'chunked_attn_bias', 'chunked_block_list',
        'chunked_block_usage', 'chunked_block_groups', 'prep_initial_states', 'has_initial_states_p',
        'last_chunk_indices_p', 'load_indices_tensor', 'store_indices_tensor', 'query_start_loc', 'query_start_loc_p',
        'padding_mask_flat', 'blocks_caching_range', 'mamba_chunks_to_block_mapping', 'seqlens_offsets_for_blocks',
        'image_seg_ids', 'indexer_block_index', 'mamba_spec_load_indices', 'mamba_spec_store_indices',
        'mamba_spec_conv_offsets'
    ])
    return attention_metadata


def round_up(value: int, k: int):
    return (value + k - 1) // k * k


# Request id of the dummy prefills a DP rank runs to match the other ranks' prefill batches.
DP_DUMMY_PREFILL_REQ_ID = str(-1)


def get_dp_padding(num_tokens: int, dp_size: int, dp_rank: int) -> int:
    if dp_size == 1:
        return 0

    group = get_dp_group().cpu_group

    num_tokens_across_dp = [0] * dp_size
    num_tokens_across_dp[dp_rank] = num_tokens
    num_tokens_tensor = torch.tensor(num_tokens_across_dp, dtype=torch.int32)
    torch.distributed.all_reduce(num_tokens_tensor, group=group)

    max_tokens_across_dp_cpu = torch.max(num_tokens_tensor).item()
    return max_tokens_across_dp_cpu - num_tokens


def with_thread_limits():
    """
    Decorator to temporarily set OMP_NUM_THREADS and PyTorch threads,
    and restore them after the function call.

    Args:
        div_omp: divide CPU cores by this for OMP_NUM_THREADS
        div_torch: divide CPU cores by this for torch.set_num_threads
    """

    def decorator(func):

        @wraps(func)
        def wrapper(*args, **kwargs):
            world_size = 1
            if torch.distributed.is_initialized():
                world_size = torch.distributed.get_world_size()
            world_size = min(world_size, 8)

            div_omp = world_size
            div_torch = world_size

            # Save original settings
            old_omp = os.environ.get("OMP_NUM_THREADS", None)
            old_torch = torch.get_num_threads()
            import psutil
            num_cores = len(psutil.Process().cpu_affinity() or [0])

            # Set new limits
            os.environ["OMP_NUM_THREADS"] = str(max(1, num_cores // div_omp))
            torch.set_num_threads(max(1, num_cores // div_torch))
            logger.warning_once(
                "Setting OMP_NUM_THREADS to %s and torch.set_num_threads to %s "
                "for %s available CPU cores and world size %s", os.environ["OMP_NUM_THREADS"], torch.get_num_threads(),
                num_cores, world_size)
            try:
                # Call the actual function
                return func(*args, **kwargs)
            finally:
                # Restore original settings
                if old_omp is None:
                    os.environ.pop("OMP_NUM_THREADS", None)
                else:
                    os.environ["OMP_NUM_THREADS"] = old_omp
                torch.set_num_threads(old_torch)

        return wrapper

    return decorator


class HPUModelRunner(HpuKVConnectorModelRunnerMixin):

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device = 'hpu',
        is_driver_worker: bool = False,
    ):
        # TODO: use ModelRunnerBase.__init__(self, vllm_config=vllm_config)
        environment.set_vllm_config(vllm_config)

        clear_config()
        finalize_config()
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        # Kimi-K3 only behaviour is gated on this flag (computed once); every other model takes the upstream path.
        self.is_kimi_k3 = is_kimi_k3_model_config(self.model_config)
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.observability_config = vllm_config.observability_config
        self.is_driver_worker = is_driver_worker
        # Replaced by an active connector once the KV caches exist (initialize_kv_cache).
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR
        # Seeded generators of preempted requests, restored when they resume as new requests.
        self._preempted_generators: dict[str, torch.Generator] = {}
        # Async scheduling: the last step's sampled ids on CPU, its copy-ready event and the request -> row map.
        self._last_async_copy: Optional[tuple[torch.Tensor, torch.hpu.Event, dict[str, int]]] = None
        # Async scheduling: for each running request skipped while its last id was a placeholder, that step's CPU
        # copy, its event and the request's row in it (None if it had none). Only the row is kept, not the map.
        self._pending_placeholder_repair: dict[str, tuple[torch.Tensor, torch.hpu.Event, Optional[int]]] = {}
        # Pipeline parallelism, earlier stages: the drafts fed to each request in its last step. The scheduler sends
        # only the ids after the accepted ones, so _update_states takes those from here.
        self._pp_fed_drafts: dict[str, list[int]] = {}
        # Number of placeholders repaired by _repair_skipped_request_placeholder (read by tests).
        self.num_skipped_placeholder_repairs = 0
        self.use_aux_hidden_state_outputs = False
        self.supports_mm_inputs = False

        self.sampler = Sampler()
        # Kept uncompiled when the sampler is compiled, for the calls with logprob_token_ids (see _run_sampling).
        self.eager_sampler = self.sampler

        # NOTE(kzawora) update_env is a hack to work around VLLMKVCache in
        # hpu-extension which selects fetch_from_cache implementation based
        # on env vars... this should be fixed in the future
        self.enable_bucketing = get_config().use_bucketing
        self.use_contiguous_pa = get_config().use_contiguous_pa
        self.skip_warmup = get_config().skip_warmup
        # DSA indexer top-k width; None for models without a sparse attention indexer. Kimi-K3.x runs dense MLA.
        self.dsa_index_topk = None if self.is_kimi_k3 else getattr(self.model_config.hf_text_config, "index_topk", None)

        model_config = self.model_config
        cache_config = self.cache_config
        scheduler_config = self.scheduler_config
        self.device = device
        self.pin_memory = is_pin_memory_available()
        self.dtype = self.model_config.dtype
        if cache_config.cache_dtype == "auto":
            self.kv_cache_dtype = self.dtype
        else:
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
        self.kv_cache_dtype_str = HPU_TORCH_DTYPE_TO_STR_DTYPE[self.kv_cache_dtype]
        self.is_pooling_model = model_config.pooler_config is not None
        self._has_heterogeneous_layers: bool = False

        self.sliding_window = model_config.get_sliding_window()
        self.interleaved_sliding_window = (is_interleaved(vllm_config.model_config.hf_text_config)
                                           and self.sliding_window)
        # Window-sized KV storage for interleaved sliding-window models
        # (issue #1832): sliding layers get a SlidingWindowManager KV cache
        # group so the scheduler frees the blocks that leave the window, and
        # the worker reads and writes them through their own group's block
        # table. Scoped to gemma4 (the window list/mask machinery this rides
        # on is gemma4-shaped today); uniform sliding-window models keep the
        # legacy full-length storage.
        self._sliding_window_kv_storage = (bool(self.interleaved_sliding_window) and bool(self.sliding_window)
                                           and self._get_model_type() == "gemma4")
        if self._sliding_window_kv_storage and vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Window-sized KV storage for sliding-window layers does not support speculative decoding yet.")
        # Gemma4 makes tokens within one image's span attend bidirectionally
        # (prefix-LM). `is_mm_prefix_lm` is upstream's own predicate, which for
        # Gemma4 resolves to use_bidirectional_attention == "vision". Still
        # scoped to gemma4: the mask below hardcodes Gemma4's semantics
        # (sliding layers only, clamped to the window), which do not hold for
        # the other prefix-LM models that predicate also covers.
        self._gemma4_mm_prefix = (self._get_model_type() == "gemma4"
                                  and getattr(model_config, "is_mm_prefix_lm", False))
        self.block_size = cache_config.block_size
        # Preferred Gaudi paged-attention kernel granularity.
        # Final kernel block size is selected per KV group during
        # initialize_kv_cache based on divisibility constraints.
        self.attn_block_size = self.block_size
        self.max_model_len = model_config.max_model_len
        self.max_num_blocks_per_req = cdiv(self.max_model_len, self.block_size)
        # Override settings when profiling a single prefill/decode
        # We can do such barbaric changes because we close vllm after the profiling
        prompt_profile_cfg, decode_profile_cfg = self._read_profiling_cfg()
        # Save original max_num_seqs before profiling inflates it.
        # Compact GDN allocation must use the real serving limit, not
        # the inflated profiling value (which equals max_model_len).
        self._original_max_num_seqs = self.scheduler_config.max_num_seqs
        if prompt_profile_cfg or decode_profile_cfg:
            self.scheduler_config.max_num_seqs = self.max_model_len
            if prompt_profile_cfg:
                self.scheduler_config.max_num_batched_tokens = prompt_profile_cfg[0] * prompt_profile_cfg[1]
        self.max_num_tokens = scheduler_config.max_num_batched_tokens

        # Attention layers that are only in the KVCacheConfig of the runner
        # (e.g., KV sharing, encoder-only attention), but not in the
        # KVCacheConfig of the scheduler.
        self.runner_only_attn_layers: set[str] = set()
        # Cached outputs.
        ## universal buffer for input_ids and positions ##
        ## necessary being used by spec decode by following GPU impl ##
        self._draft_token_ids: Optional[Union[list[list[int]], torch.Tensor]] = None
        # The requests of _draft_token_ids' rows, in the batch order they were proposed in.
        self._draft_token_req_ids: Optional[list[str]] = None
        # Async scheduling: the drafts the next step's inputs take (see _record_draft_token_ids).
        self._async_spec_draft_token_ids: Optional[torch.Tensor] = None
        # Async scheduling: this step's batch rows whose sample is discarded (a prefill chunk that does not finish
        # its prompt), set by _prepare_inputs.
        self.invalid_req_indices: list[int] = []
        self.input_ids_cpu = torch.zeros(self.max_num_tokens,
                                         dtype=torch.int32,
                                         device="cpu",
                                         pin_memory=self.pin_memory)
        self.positions_cpu = torch.zeros(self.max_num_tokens,
                                         dtype=torch.int64,
                                         device="cpu",
                                         pin_memory=self.pin_memory)
        self.positions_np = self.positions_cpu.numpy()
        self.prefill_use_fusedsdpa = get_config().prompt_attn_impl == 'fsdpa_impl'
        ###############################################################

        # Model-related.
        self.num_attn_layers = self.model_config.get_num_layers_by_block_type(self.parallel_config, "attention")
        self.num_query_heads = self.model_config.get_num_attention_heads(self.parallel_config)
        self.num_kv_heads = self.model_config.get_num_kv_heads(self.parallel_config)
        self.head_size = self.model_config.get_head_size()
        self.hidden_size = self.model_config.get_hidden_size()
        logger.debug("model config: %s", self.model_config)

        self.attn_backend = get_attn_backend(
            self.head_size,
            self.dtype,
            self.kv_cache_dtype_str,
            use_mla=self.model_config.use_mla,
        )
        self.attn_backend_name = getattr(self.attn_backend, "__name__", None)
        # Mult-modal-related.
        self.mm_registry = MULTIMODAL_REGISTRY
        self.uses_mrope = model_config.uses_mrope
        # P/D: a KV producer reports the M-RoPE position delta of each new request in its step's
        # KVConnectorOutput, so a decode instance without the multimodal inputs can place its tokens.
        kv_transfer_config = vllm_config.kv_transfer_config
        self._reports_mrope_position_deltas = (self.uses_mrope and kv_transfer_config is not None
                                               and kv_transfer_config.is_kv_producer)
        self._mrope_position_deltas: dict[str, int] = {}

        # Upstream PR #57913 moved this probe off MultiModalRegistry onto ModelConfig.
        self.supports_mm_inputs = model_config.supports_multimodal_inputs
        if self.supports_mm_inputs:
            self.is_mm_embed = self._make_buffer(self.max_num_tokens, dtype=torch.bool)
            self.model_config_copy = copy.deepcopy(self.model_config)
        # Upstream PR #74297 dropped ModelConfig.is_multimodal_raw_input_only_model; read the registry info it wrapped.
        self.is_multimodal_raw_input_supported = model_config._model_info.supports_multimodal_raw_input_only

        if self.model_config.is_encoder_decoder:
            # Maximum length of the encoder input, only for encoder-decoder
            # models.
            self.max_encoder_len = scheduler_config.max_num_encoder_input_tokens
        else:
            self.max_encoder_len = 0

        mamba_like = ["mamba", "gdn_attention", "linear_attention"]

        self.num_mamba_like_layers = sum(
            self.model_config.get_num_layers_by_block_type(self.parallel_config, block_type)
            for block_type in mamba_like)

        # Models whose mamba layers get relabeled "linear_attention" by
        # transformers>=5's remap_legacy_layer_types (config.get_text_config()
        # normalizes legacy "mamba"/"attention" hybrid layer_types to
        # "linear_attention"/"full_attention"), but which are plain mamba
        # hybrids, not true GDN/linear-attention models. Left unguarded,
        # get_num_layers_by_block_type(..., "linear_attention") matches these
        # relabeled mamba layers, so num_gdn is misdetected as >0 below. That
        # skips the block_size=528 alignment for Granite 4.0-H (see
        # initialize_kv_cache) and re-triggers "not warmed-up" recompilations /
        # non-deterministic tool-calling output.
        self.num_gdn = 0
        if (self.num_mamba_like_layers > 0 and self.model_config.hf_config.model_type != "granitemoehybrid"):
            # Auto-enable hybrid cache for GDN/mamba-like models.
            gdn_types = ["gdn_attention", "linear_attention"]
            self.num_gdn = sum(
                vllm_config.model_config.get_num_layers_by_block_type(vllm_config.parallel_config, bt)
                for bt in gdn_types)
            if self.num_gdn > 0:
                # Default: hybrid=1, compact=1, naive_mamba_sharing=0
                # Only set if user hasn't explicitly provided a value.
                if not os.environ.get("VLLM_USE_HYBRID_CACHE"):
                    os.environ["VLLM_USE_HYBRID_CACHE"] = "1"
                if not os.environ.get("VLLM_USE_NAIVE_MAMBA_CACHE_SHARING"):
                    os.environ["VLLM_USE_NAIVE_MAMBA_CACHE_SHARING"] = "0"
                if not os.environ.get("VLLM_COMPACT_GDN"):
                    # Auto-disable compact GDN for PD disaggregated serving.
                    # Prefix caching is supported: the compact state rows
                    # mirror the shared block table (see
                    # prepare_mamba_state_idxs and the compact allocation
                    # below in initialize_kv_cache).
                    incompatible = self.vllm_config.kv_transfer_config is not None
                    os.environ["VLLM_COMPACT_GDN"] = "0" if incompatible else "1"
                    if incompatible:
                        logger.warning_once("Compact GDN auto-disabled: incompatible with "
                                            "PD disaggregated serving")
                logger.info(
                    "GDN layers detected (%d): "
                    "VLLM_USE_HYBRID_CACHE=%s, "
                    "VLLM_USE_NAIVE_MAMBA_CACHE_SHARING=%s, "
                    "VLLM_COMPACT_GDN=%s", self.num_gdn, os.environ["VLLM_USE_HYBRID_CACHE"],
                    os.environ["VLLM_USE_NAIVE_MAMBA_CACHE_SHARING"], os.environ["VLLM_COMPACT_GDN"])

        hf_text_config = self.model_config.hf_text_config
        self.mamba_chunk_size_is_explicit = (self.num_mamba_like_layers > 0
                                             and (getattr(hf_text_config, "mamba_chunk_size", None) is not None
                                                  or getattr(hf_text_config, "chunk_size", None) is not None))

        # For HPU GDN, use configured chunk size when explicitly provided;
        # otherwise default to 128 to match bucket alignment.
        if self.num_mamba_like_layers > 0:
            self.mamba_chunk_size = (self.model_config.get_mamba_chunk_size()
                                     if self.mamba_chunk_size_is_explicit else 128)
        else:
            self.mamba_chunk_size = 0
        self.mamba_split_prefill_graph = get_config().mamba_split_prefill_graph
        # Set from the KV cache spec in initialize_kv_cache; strict until then.
        self._mamba_reads_chunk_grid = True

        self.use_hybrid_cache = os.getenv('VLLM_USE_HYBRID_CACHE', 'false').strip().lower() in ("1", "true")
        self.use_naive_mamba_cache_sharing = os.getenv('VLLM_USE_NAIVE_MAMBA_CACHE_SHARING',
                                                       'true').strip().lower() in ("1", "true")

        # Compact GDN/linear_attention state slot allocator.
        # GDN recurrent states are fixed-size per request (independent of
        # sequence length), so we can allocate fewer slots than num_blocks.
        # GDN layers cannot as_strided-split one raw state buffer
        # (aot_autograd rejects in-place mutation of mixed-dtype views), so
        # each GDN layer gets a contiguous state tensor. Tensors are keyed
        # by (spec, layer_pos, num_slots) in initialize_kv_cache, so layers
        # at the same position with equal specs share one tensor across GDN
        # groups. Cross-group writes to that shared tensor never alias:
        # under prefix caching each row mirrors a block id, and the single
        # BlockPool issues block ids unique across KV cache groups; without
        # prefix caching the base-slot formula below gives each group a
        # disjoint row range inside the shared tensor.
        # Without prefix caching, request `req` with base_slot `s` in group
        # `g` uses tensor index `s * num_gdn_groups + g + 1` (1-based, slot 0
        # unused); tensor size max_num_reqs * num_gdn_groups + 2 (last row is
        # the dead pad that torch.remainder(-1, total) must land on).
        # With prefix caching the slot bookkeeping is bypassed entirely and
        # the rows mirror the shared block table directly (row b == block b),
        # so the tensor holds num_blocks + 1 rows exactly like the
        # non-compact layout (prepare_mamba_state_idxs).
        self._compact_gdn_enabled = os.environ.get("VLLM_COMPACT_GDN", "1").strip().lower() in ("1", "true")
        self._compact_gdn_group_ids: set[int] = set()
        self._compact_gdn_group_offset: dict[int, int] = {}  # {group_idx: g_offset}
        self._num_gdn_groups = 0  # set during initialize_kv_cache
        self._gdn_slot_free_list: list[int] = []  # stack of free base-slot IDs
        self._gdn_req_to_base_slot: dict[str, int] = {}

        # Lazy initialization
        # self.model: nn.Module  # set after load_model
        self.kv_caches: list[torch.Tensor] = []
        self.inc_initialized_successfully = False
        self._is_inc_finalized = False

        self.attn_groups: list[list[AttentionGroup]] = []
        # mm_hash -> encoder_output
        self.encoder_cache: dict[str, torch.Tensor] = {}
        # Set up speculative decoding.
        # NOTE(Chendi): Speculative decoding is only enabled for the last rank
        # in the pipeline parallel group.
        if self.speculative_config:
            if self.speculative_config.method == "ngram":
                self.drafter = NgramProposer(self.vllm_config)
            elif uses_eagle_proposer(self.speculative_config):
                from vllm_gaudi.v1.spec_decode.hpu_eagle import HpuEagleProposer
                self.drafter = HpuEagleProposer(self.vllm_config, self.device, self)  # type: ignore
                if self.speculative_config.method == "eagle3":
                    self.use_aux_hidden_state_outputs = True
            elif self.speculative_config.method == "medusa":
                raise NotImplementedError("Medusa speculative decoding is not supported on HPU.")
            else:
                raise ValueError("Unknown speculative decoding method: "
                                 f"{self.speculative_config.method}")
            self.rejection_sampler = RejectionSampler(self.sampler)
        # Speculative decoding on a Mamba2 hybrid (set in load_model): the
        # decode step verifies 1 + K tokens per request and the mamba layers
        # resume from the state slot of the last accepted token, see
        # HPUMambaMixer2. _mamba_num_accepted maps req_id -> tokens the
        # request accepted in its last step (accepted drafts + 1); it lives
        # outside the persistent batch so it survives the remove/re-add of
        # requests that are not scheduled for a step. With prefix caching the
        # state slots move along the block table, and _mamba_state_col maps
        # req_id -> the first column of the slots of its last decode step (see
        # _mamba_spec_window_cols).
        self._mamba_spec_decode = False
        self._mamba_num_accepted: dict[str, int] = {}
        self._mamba_state_col: dict[str, int] = {}
        # Pipeline parallelism, earlier stages: req_id -> (tokens up to the first query token, most valid tokens) of
        # the request's last decode step, until the step's accepted count is known (_pp_settle_mamba_spec_steps).
        self._pp_mamba_pending: dict[str, tuple[int, int]] = {}
        # The block tables that hold those slots (see may_reinitialize_input_batch).
        self._mamba_spec_group_ids: frozenset[int] = frozenset()
        # Async scheduling with speculative decoding keeps the previous step's
        # results on the device: the drafts each of its rows verified, and the
        # valid output tokens per row (see _async_spec_shift). Requests that
        # skip a step read _mamba_num_accepted instead, which each step's async
        # output records (see _async_spec_accepted_recorder).
        self._async_spec_prev_num_drafts: Optional[np.ndarray] = None
        self._async_spec_prev_num_valid: Optional[torch.Tensor] = None
        # Prefix caching: the accepted count each row resumes with, which is 1
        # where the step moved its boundary state into its first slot (see
        # _mamba_spec_boundary_plan); else its valid tokens. And this step's
        # delta (see _async_spec_shift), which the boundary copies need.
        self._async_spec_prev_resume_valid: Optional[torch.Tensor] = None
        self._async_spec_delta: Optional[torch.Tensor] = None

        # Keep in int64 to avoid overflow with long context
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.seq_lens = self._make_buffer(self.max_num_reqs, dtype=torch.int32)

        # Keep in int64 to avoid overflow with long context
        self.arange_np = np.arange(max(self.max_num_reqs + 1, self.max_model_len, self.max_num_tokens), dtype=np.int64)

        # Layer pairings for cross-layer KV sharing.
        # If an Attention layer `layer_name` is in the keys of this dict, it
        # means this layer will perform attention using the keys and values
        # from the KV cache of `shared_kv_cache_layers[layer_name]`.
        self.shared_kv_cache_layers: dict[str, str] = {}
        self.kv_sharing_fast_prefill_eligible_layers: set[str] = set()

        # Request states.
        self.requests: dict[str, CachedRequestState] = {}
        # Persistent batch.

        self.input_batch = InputBatch(
            max_num_reqs=self.scheduler_config.max_num_seqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[self.block_size],
            kernel_block_sizes=[self.block_size],
            is_spec_decode=bool(self.vllm_config.speculative_config),
            logitsprocs=build_logitsprocs(self.vllm_config, self.device, self.pin_memory, self.is_pooling_model,
                                          self.vllm_config.model_config.logits_processors),
            **self._thinking_budget_args(),
        )

        self.use_async_scheduling = self.scheduler_config.async_scheduling
        # Pipeline parallelism: per-token shape and dtype of each received intermediate tensor, set on first use.
        self._pp_token_specs: dict[str, tuple[torch.Size, torch.dtype]] | None = None
        self.use_structured_output: bool = False  # Default to false. Set to true when needed during a run
        # Cache token ids on device to avoid h2d copies
        self.input_ids_hpu = torch.zeros(
            self.max_num_tokens, dtype=torch.int32, device=self.device,
            pin_memory=self.pin_memory) if self.use_async_scheduling else None
        self.async_output_copy_stream = torch.hpu.Stream() if \
            self.use_async_scheduling else None
        # Async scheduling with speculative decoding (see HpuPlatform): the
        # host builds the next step before this step's drafts are verified, so
        # it assumes they are all accepted and the device corrects.
        self.use_async_spec_decode = self.use_async_scheduling and self.speculative_config is not None
        assert not self.use_async_spec_decode or (uses_eagle_proposer(self.speculative_config)
                                                  and self.speculative_config.num_speculative_tokens == 1), \
            "Async scheduling supports speculative decoding only with one draft token of an EAGLE-style drafter."
        assert not (self.use_async_spec_decode and self.use_contiguous_pa), \
            "Async scheduling with speculative decoding requires VLLM_CONTIGUOUS_PA=false."
        self.mem_margin = None
        self.use_merged_prefill = get_config().merged_prefill

        self.use_hpu_graph = not self.model_config.enforce_eager
        self.max_batch_size = self.scheduler_config.max_num_seqs
        self.max_num_seqs = self.scheduler_config.max_num_seqs
        if prompt_profile_cfg:
            self.max_prefill_batch_size = prompt_profile_cfg[0]
        else:
            self.max_prefill_batch_size = with_default(get_config().VLLM_PROMPT_BS_BUCKET_MAX, 1)
        self.seen_configs: set = set()
        self.max_num_batched_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_cudagraph_capture_size = self.vllm_config.compilation_config.max_cudagraph_capture_size
        if self.max_cudagraph_capture_size is None:
            self.max_cudagraph_capture_size = self.max_num_batched_tokens
        self.use_prefix_caching = (self.vllm_config.cache_config.enable_prefix_caching)
        self.bucketing_manager = HPUBucketingManager()
        max_num_prefill_seqs = self.max_num_seqs if self.use_merged_prefill \
                               else self.max_prefill_batch_size
        if self.enable_bucketing:
            logger.info("Bucketing is ON.")
            num_speculative_tokens = self.speculative_config.num_speculative_tokens if self.speculative_config else 0
            self.bucketing_manager.initialize(max_num_seqs=self.max_num_seqs,
                                              max_num_prefill_seqs=max_num_prefill_seqs,
                                              block_size=self.block_size,
                                              max_num_batched_tokens=self.max_num_batched_tokens,
                                              max_model_len=self.max_model_len,
                                              num_speculative_tokens=num_speculative_tokens,
                                              mamba_chunk_size=self.mamba_chunk_size,
                                              mamba_chunk_size_is_explicit=self.mamba_chunk_size_is_explicit)
            self.graphed_buckets: set[Any] = set()
            self.graphed_multimodal_buckets: set[Any] = set()
        else:
            logger.info("Bucketing is OFF.")
        self._mm_warmup_processor = None

        self._PAD_SLOT_ID = -1
        self._PAD_BLOCK_ID = -1
        self._MAMBA_PAD_BLOCK_ID = -1
        self._dummy_num_blocks = 0
        self._num_attn_blocks = 0

        if self.vllm_config.parallel_config.data_parallel_size > 1 and htorch.utils.internal.is_lazy(
        ) and not self.model_config.enforce_eager:
            from vllm import envs
            # disable device group for dp synchronization when hpu graph is
            # turned on since it's not captured and causes issues
            envs.VLLM_DISABLE_NCCL_FOR_DP_SYNCHRONIZATION = True

        self.logits_rounding = 1
        # High-level profiler
        self.profiler = HabanaHighLevelProfiler()
        self.profiler_counter_helper = HabanaProfilerCounterHelper()

        self.debug_fwd = init_debug_logger('fwd')

        self.get_dp_padding = partial(get_dp_padding,
                                      dp_size=self.parallel_config.data_parallel_size,
                                      dp_rank=self.parallel_config.data_parallel_rank)

        self.scheduler_output: SchedulerOutput | None = None
        self.warmup_mode: bool = False
        self.batch_changed: bool = False
        # WA for chunked attention support
        self.model_has_chunked_attention = False
        self.is_causal = False

    def _resolve_block(self, block_id):
        if not getattr(self, 'defragmenter', None):
            return block_id

        return self.defragmenter.resolve(block_id)

    def _resolve_all_blocks(self, block_table_list: list[list[int]]) -> list[list[int]]:
        if not getattr(self, 'defragmenter', None):
            return [[self._resolve_block(b) for b in bl] for bl in block_table_list]

        return self.defragmenter.resolve_all(block_table_list)

    def reset_encoder_cache(self) -> None:
        """Clear the HPU-side encoder cache storing vision embeddings.

        This should be called when model weights are updated to ensure
        stale embeddings computed with old weights are not reused.
        """
        self.encoder_cache.clear()

    def get_encoder_cache_bytes(self) -> int:
        """Return the device bytes to keep free of KV cache for the multimodal encoder cache.

        Upstream reserves this in its profiling run, sized by the scheduler's encoder cache budget at the model's
        multimodal embedding width, under the same conditions as here. The HPU profiling run executes no encoder,
        so the size is computed instead.

        Returns:
            The bytes; 0 when this stage runs no encoder.
        """
        # Only the first pipeline stage runs the encoder.
        if not self.supports_mm_inputs or not get_pp_group().is_first_rank:
            return 0
        mm_config = self.model_config.multimodal_config
        if mm_config is None or mm_config.skip_mm_profiling:
            return 0
        from vllm.multimodal.encoder_budget import MultiModalBudget
        budget = MultiModalBudget(self.vllm_config, self.mm_registry, enable_cache=False)
        # Embedding-only inputs (every modality limit 0) skip the encoder.
        if budget.get_encoder_budget() <= 0 or not budget.mm_max_toks_per_item:
            return 0
        width = self._encoder_output_width()
        # The budget counts embeddings, but HPU caches the scattered placeholder tensor (mm_position.length rows)
        # when is_embed is set, so the cache can take more than this.
        num_bytes = budget.encoder_cache_size * width * get_dtype_size(self.model_config.dtype)
        logger.info("Reserving %s of the KV cache memory for the multimodal encoder cache (%d tokens, width %d, %s)",
                    format_bytes(num_bytes), budget.encoder_cache_size, width, self.model_config.dtype)
        return num_bytes

    def _encoder_output_width(self) -> int:
        """Width of one encoder output row, as the encoder cache holds it."""
        model = self.get_model()
        # Deepstack towers (Qwen3-VL and similar) return their multiscale features next to the main embedding.
        width = getattr(model, "visual_dim", 0) + getattr(model, "multiscale_dim", 0)
        return width or self.model_config.get_inputs_embeds_size()

    def _make_buffer(self, *size: Union[int, torch.SymInt], dtype: torch.dtype, numpy: bool = True) -> CpuGpuBuffer:
        return CpuGpuBuffer(*size, dtype=dtype, device=self.device, pin_memory=self.pin_memory, with_numpy=numpy)

    def prepare_mamba_state_idxs(self, req_indices, block_table_offsets, target_bs, group_ids=None):
        """State block ids at block_table_offsets per KV cache group, padded to target_bs: [num_groups, target_bs].

        With group_ids only those groups are read and the others get pad ids.
        Speculative decoding passes _mamba_spec_group_ids: only those tables
        have its extra state columns, which can lie past an attention table's
        last column.
        """
        num_indices = len(req_indices)
        all_state_indices_cpu = []
        for group_idx in range(len(self.input_batch.block_table.block_tables)):
            if group_idx in self._compact_gdn_group_ids and not self.use_prefix_caching:
                g_offset = self._compact_gdn_group_offset[group_idx]
                state_indices_cpu = torch.zeros(num_indices, dtype=torch.int32)
                for i, req_idx in enumerate(req_indices):
                    req_id = self.input_batch.req_ids[req_idx]
                    base_slot = self._gdn_req_to_base_slot[req_id]
                    state_indices_cpu[i] = base_slot * self._num_gdn_groups + g_offset + 1
            elif group_ids is not None and group_idx not in group_ids:
                state_indices_cpu = torch.full((num_indices, ), self._MAMBA_PAD_BLOCK_ID, dtype=torch.int32)
            else:
                block_table_cpu_tensor = self.input_batch.block_table[group_idx].get_cpu_tensor()
                state_indices_cpu = block_table_cpu_tensor[req_indices, block_table_offsets].clone()
                # Compact GDN with prefix caching reuses this mapping
                # directly: state rows are block-identical to the
                # non-compact layout (row b == block b), so no cross-group
                # offset arithmetic is needed. This is collision-free even
                # when layers at the same position in different GDN groups
                # share one state tensor (see the allocation in
                # initialize_kv_cache), because the single BlockPool issues
                # block ids unique across KV cache groups. Row 0 is the
                # engine null block (the kernels' state_indices == 0 zero
                # guard); row num_blocks is the dead pad that remainder(-1,
                # num_blocks + 1) lands on for -1 pad lanes.

            if num_indices < target_bs:
                pad_val = -1 if group_idx in self._compact_gdn_group_ids else self._MAMBA_PAD_BLOCK_ID
                padding = torch.full((target_bs - num_indices, ), pad_val, dtype=torch.int32, device='cpu')
                state_indices_cpu = torch.cat([state_indices_cpu, padding])

            all_state_indices_cpu.append(state_indices_cpu)

        return torch.stack(all_state_indices_cpu, dim=0)  # Shape: [num_groups, target_bs]

    def _prepare_mamba_spec_decode_idxs(self, req_indices, target_bs, num_tokens, window_cols=None):
        """Mamba2 state indices of a speculative decode step (see HPUMambaMixer2).

        With K speculative tokens a request owns 1 + K state blocks per mamba
        group, block table columns 0..K. With prefix caching they move along
        the table: window_cols holds per request the first column of the
        previous step's slots and of this step's (see _mamba_spec_window_cols).
        The step resumes from the previous slots at num_accepted - 1, i.e. the
        state after the previous step's last accepted token, and writes the
        state after query token t to slot t.
        Returns load [num_groups, target_bs], store [num_groups, target_bs,
        num_tokens] and the conv window offsets [target_bs].
        """
        req_ids = self.input_batch.req_ids
        last_accepted = [
            self._mamba_num_accepted.get(req_ids[i] if i < len(req_ids) else None, 1) - 1 for i in req_indices
        ]
        prev_cols, curr_cols = window_cols or ([0] * len(req_indices), [0] * len(req_indices))
        groups = self._mamba_spec_group_ids
        load = self.prepare_mamba_state_idxs(req_indices,
                                             [col + offset for col, offset in zip(prev_cols, last_accepted)], target_bs,
                                             groups)
        store = torch.stack([
            self.prepare_mamba_state_idxs(req_indices, [col + t for col in curr_cols], target_bs, groups)
            for t in range(num_tokens)
        ],
                            dim=-1)
        conv_offsets = torch.zeros(target_bs, dtype=torch.int32)
        conv_offsets[:len(req_indices)] = torch.tensor(last_accepted, dtype=torch.int32)
        return load, store, conv_offsets

    def _mamba_spec_window_cols(self, req_indices, context_lens, num_scheduled_tokens) -> tuple[list[int], list[int]]:
        """First block table columns of the Mamba2 state slots of a decode step with drafts and prefix caching.

        With prefix caching a mamba block table is indexed by position:
        column j holds the state after (j + 1) * mamba_block_size tokens. As
        upstream, a step's 1 + K slots start at the column of its last query
        token (curr), and it resumes from the previous step's slots (prev).
        Returns (prev, curr) per request and records curr for the next step.
        """
        block_size = self.cache_config.mamba_block_size
        prev_cols, curr_cols = [], []
        for i, req_idx in enumerate(req_indices):
            req_id = self.input_batch.req_ids[req_idx]
            num_computed = int(context_lens[i])
            curr = cdiv(num_computed + int(num_scheduled_tokens[i]), block_size) - 1
            # Without a decode step before, the state is where the last prefill
            # chunk left it: in the column of its last token.
            prev_cols.append(self._mamba_state_col.get(req_id, max(num_computed - 1, 0) // block_size))
            curr_cols.append(curr)
            self._mamba_state_col[req_id] = curr
        return prev_cols, curr_cols

    def _pp_record_mamba_spec_step(self, scheduler_output: "SchedulerOutput", num_decodes: int, num_reqs: int) -> None:
        """Earlier pipeline stage: the Mamba2 bookkeeping the last stage does when it samples (see sample_tokens).

        Prefill rows leave their state in slot 0. A decode row's accepted count is known here only once the
        request is scheduled again, so the step is kept until then (_pp_settle_mamba_spec_steps).
        """
        for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            if i >= num_decodes:
                self._mamba_num_accepted[req_id] = 1
                self._mamba_state_col.pop(req_id, None)
                self._pp_mamba_pending.pop(req_id, None)
                continue
            num_drafts = len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))
            num_running = (int(self.input_batch.num_computed_tokens_cpu[i]) +
                           scheduler_output.num_scheduled_tokens[req_id] - num_drafts)
            self._pp_mamba_pending[req_id] = (num_running, 1 + num_drafts)

    def _pp_settle_mamba_spec_steps(self, scheduler_output: "SchedulerOutput") -> None:
        """Earlier pipeline stage: set the accepted count of a request's last decode step when it is scheduled again.

        The scheduler rolled num_computed_tokens back past the rejected drafts, so the step's valid tokens, what the
        last stage stores in _mamba_num_accepted, are num_computed_tokens - num_running + 1. Requests left out of
        this step keep their record (pipeline parallelism alternates batches). A KV-load rollback gives a count
        below 1: resume from slot 0. Without prefix caching the slots are the request's own, so no state is copied.
        """
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, num_computed in zip(cached.req_ids, cached.num_computed_tokens):
            step = self._pp_mamba_pending.pop(req_id, None)
            if step is not None:
                num_running, max_valid = step
                self._mamba_num_accepted[req_id] = min(max(num_computed - num_running + 1, 1), max_valid)

    def _copy_mamba_spec_boundary_states(self, scheduler_output: "SchedulerOutput", num_decodes: int) -> None:
        """Copy the Mamba2 states at block boundaries that this step's accepted tokens crossed (prefix caching).

        A decode step writes the state after each of its query tokens to its
        slots (see _mamba_spec_window_cols). Column j must hold the state after
        (j + 1) * mamba_block_size tokens once the request has passed that
        point, since the KV cache manager may cache that block. So when the
        accepted tokens cross a boundary, the state there is copied to its
        column, as upstream's postprocess_mamba does: the recurrent state of
        the slot of that token, and the conv window from that token on. When
        the boundary column is the first slot, the request resumes from it.
        Runs with synchronous scheduling, once the step's accepted tokens are
        known.
        """
        block_size = self.cache_config.mamba_block_size
        rows, src_cols, biases, dest_cols = [], [], [], []
        for i, req_id in enumerate(self.input_batch.req_ids[:num_decodes]):
            num_accepted = self._mamba_num_accepted.get(req_id, 1)
            # The tokens whose state is in the first slot: up to and including
            # the step's first query token.
            num_running = (int(self.input_batch.num_computed_tokens_cpu[i]) +
                           scheduler_output.num_scheduled_tokens[req_id] -
                           len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())))
            aligned = (num_running + num_accepted - 1) // block_size * block_size
            if aligned < num_running:
                continue
            src, bias, dest = self._mamba_state_col[req_id], aligned - num_running, aligned // block_size - 1
            if dest == src:
                self._mamba_num_accepted[req_id] = 1
                if bias == 0:
                    continue
            rows.append(i)
            src_cols.append(src)
            biases.append(bias)
            dest_cols.append(dest)
        if not rows:
            return

        from vllm_gaudi.ops.hpu_mamba_mixer2 import HPUMambaMixer2
        forward_context = self.vllm_config.compilation_config.static_forward_context
        rows_t, src_cols_t, dest_cols_t = torch.tensor(rows), torch.tensor(src_cols), torch.tensor(dest_cols)
        biases_t = torch.tensor(biases)
        bias_t = biases_t.to(torch.int32).to(self.device).view(-1, 1, 1)
        for group_idx, group in enumerate(self.kv_cache_config.kv_cache_groups):
            if not is_mamba_group(group):
                continue
            block_table = self.input_batch.block_table[group_idx].get_cpu_tensor()
            ssm_src = block_table[rows_t, src_cols_t + biases_t].long().to(self.device)
            conv_src = block_table[rows_t, src_cols_t].long().to(self.device)
            dest = block_table[rows_t, dest_cols_t].long().to(self.device)
            for layer_name in group.layer_names:
                layer = forward_context.get(layer_name)
                if not isinstance(layer, HPUMambaMixer2):
                    continue
                conv_state, ssm_state = layer.kv_cache[0], layer.kv_cache[1]
                ssm_state.index_copy_(0, dest, ssm_state.index_select(0, ssm_src))
                # The conv window from the boundary token on becomes the
                # window's history, which is its first width - 1 rows.
                state_len = layer.conv_kernel_size - 1
                window = conv_state.index_select(0, conv_src)
                history = window[:, :state_len]
                for offset in range(1, window.size(1) - state_len + 1):
                    history = torch.where(bias_t == offset, window[:, offset:offset + state_len], history)
                dest_window = conv_state.index_select(0, dest)
                conv_state.index_copy_(0, dest, torch.cat([history, dest_window[:, state_len:]], dim=1))

    @staticmethod
    def _mamba_spec_boundary_plan(num_running: torch.Tensor, num_valid: torch.Tensor, src_cols: torch.Tensor,
                                  block_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The decisions of _copy_mamba_spec_boundary_states as tensors, for async scheduling.

        Per decode row: num_running are the tokens up to and including its
        first query token, num_valid its accepted drafts + 1, src_cols the
        first column of its slots. With async scheduling the first two are only
        known on the device, so _copy_mamba_spec_boundary_states_async plans
        every possible pair of them on the host (elementwise, any shape).

        Returns per row whether to copy, the slot of the boundary token (bias),
        the destination column, and the accepted count the next step resumes
        with: 1 where the boundary column is the first slot (dest == src).
        """
        last = num_running + num_valid - 1
        aligned = last // block_size * block_size
        crossing = aligned >= num_running
        bias = (aligned - num_running).clamp(min=0)
        dest_cols = aligned // block_size - 1
        same = crossing & (dest_cols == src_cols)
        do_copy = crossing & ~(same & (bias == 0))
        resume_valid = torch.where(same, torch.ones_like(num_valid), num_valid)
        return do_copy, bias, dest_cols, resume_valid

    def _copy_mamba_spec_boundary_states_async(self, scheduler_output: "SchedulerOutput", num_decodes: int,
                                               num_valid: torch.Tensor) -> torch.Tensor:
        """_copy_mamba_spec_boundary_states for async scheduling: the copies run on the device.

        num_valid [rows] are the step's valid tokens per row, decodes first.
        Their counts on the host are delta ahead (see _async_spec_shift), up to
        num_speculative_tokens, and its accepted drafts reach at most as far
        beyond. So only a row whose host count is that close to a block
        boundary can cross one. For those rows the host plans every (delta,
        valid tokens) pair with its block table, as the synchronous copies do,
        and the device picks the pair that happened, using the same index ops
        as _async_spec_shift. Rows that cross nothing write to the pad block.
        Most steps have no such row.
        Returns the accepted count each row resumes with (num_valid itself if
        no row is close to a boundary).
        """
        block_size = self.cache_config.mamba_block_size
        spread = self.speculative_config.num_speculative_tokens
        rows, host_running, src_cols = [], [], []
        for i, req_id in enumerate(self.input_batch.req_ids[:num_decodes]):
            running = (int(self.input_batch.num_computed_tokens_cpu[i]) +
                       scheduler_output.num_scheduled_tokens[req_id] -
                       len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())))
            if (running + spread) // block_size * block_size >= running - spread:
                rows.append(i)
                host_running.append(running)
                src_cols.append(self._mamba_state_col[req_id])
        if not rows:
            return num_valid

        # The plan of every pair, on the host; pair p = delta * width + valid - 1.
        width = spread + 1
        pair_delta = torch.arange(width).repeat_interleave(width)
        pair_valid = torch.arange(1, width + 1).repeat(width)
        src = torch.tensor(src_cols).view(-1, 1).expand(-1, width * width)
        do_copy, bias, dest_cols, resume = self._mamba_spec_boundary_plan(
            torch.tensor(host_running).view(-1, 1) - pair_delta, pair_valid.expand(len(rows), -1), src, block_size)
        rows_cpu = torch.tensor(rows).view(-1, 1)
        mamba_groups = [(group_idx, group) for group_idx, group in enumerate(self.kv_cache_config.kv_cache_groups)
                        if is_mamba_group(group)]
        plan_fields = []
        for group_idx, _ in mamba_groups:
            table = self.input_batch.block_table[group_idx].get_cpu_tensor()
            last_col = table.shape[1] - 1
            plan_fields += [
                table[rows_cpu, (src + bias).clamp(max=last_col)],
                table[rows_cpu, src],
                torch.where(do_copy, table[rows_cpu, dest_cols.clamp(0, last_col)], self._MAMBA_PAD_BLOCK_ID),
            ]
        # [delta, field, row, valid tokens]
        plan = torch.stack([f.to(torch.int32) for f in plan_fields + [bias, resume]]).view(-1, len(rows), width, width)
        plan = async_h2d_copy(plan.permute(2, 0, 1, 3).contiguous(), device=self.device)

        # The pair that happened, per row: by its valid tokens, then by its delta.
        rows_t = async_h2d_copy(rows, dtype=torch.long, device=self.device)
        valid_idx = (num_valid.index_select(0, rows_t) - 1).clamp(min=0).to(torch.long).view(1, -1, 1)
        valid_idx = valid_idx.expand(plan.shape[1], -1, 1)
        delta = None if self._async_spec_delta is None else self._async_spec_delta.index_select(0, rows_t)
        picked = plan[0].gather(2, valid_idx).squeeze(2)
        if delta is not None:
            for d in range(1, width):
                picked = torch.where((delta == d).view(1, -1), plan[d].gather(2, valid_idx).squeeze(2), picked)
        bias_t = picked[-2].view(-1, 1, 1)

        from vllm_gaudi.ops.hpu_mamba_mixer2 import HPUMambaMixer2
        forward_context = self.vllm_config.compilation_config.static_forward_context
        for g, (_, group) in enumerate(mamba_groups):
            ssm_src, conv_src, dest = (picked[3 * g + k].to(torch.long) for k in range(3))
            for layer_name in group.layer_names:
                layer = forward_context.get(layer_name)
                if not isinstance(layer, HPUMambaMixer2):
                    continue
                conv_state, ssm_state = layer.kv_cache[0], layer.kv_cache[1]
                ssm_state.index_copy_(0, dest, ssm_state.index_select(0, ssm_src))
                # As _copy_mamba_spec_boundary_states: the conv window from the
                # boundary token on becomes the window's history.
                state_len = layer.conv_kernel_size - 1
                window = conv_state.index_select(0, conv_src)
                history = window[:, :state_len]
                for offset in range(1, window.size(1) - state_len + 1):
                    history = torch.where(bias_t == offset, window[:, offset:offset + state_len], history)
                dest_window = conv_state.index_select(0, dest)
                conv_state.index_copy_(0, dest, torch.cat([history, dest_window[:, state_len:]], dim=1))

        # Every row's count: the planned one where a row was planned.
        slot = [-1] * num_valid.shape[0]
        for k, row in enumerate(rows):
            slot[row] = k
        slot_t = async_h2d_copy(slot, dtype=torch.long, device=self.device)
        return torch.where(slot_t >= 0, picked[-1].index_select(0, slot_t.clamp(min=0)), num_valid)

    def _drop_stale_mamba_blocks(self, blocks: torch.Tensor, group_idx: int, req_index: int, first_col: int) -> None:
        """Turn the block boundary writes of a prefill chunk to stale columns into padding (drafts, prefix caching).

        blocks are the ids of block table columns first_col.. that the chunk
        writes the states at its block boundaries to, the last one its final
        state. With drafts the KV cache manager moves the extra state blocks a
        chunk leaves behind to the end of the request's row and nulls their
        old columns, but the worker appends to the row, so those columns keep
        the ids. Only the last occurrence of an id in a row is live, and a
        write to an earlier one would overwrite the block where it lives now.
        """
        table = self.input_batch.block_table[group_idx]
        row = table.get_cpu_tensor()[req_index, :int(table.num_blocks_per_row[req_index])]
        for k in range(blocks.numel() - 1):
            if bool((row[first_col + k + 1:] == blocks[k]).any()):
                blocks[k] = self._MAMBA_PAD_BLOCK_ID

    def _async_spec_shift_active(self, scheduler_output) -> bool:
        """Whether this step's token counts may be ahead of the verified tokens.

        Async scheduling with speculative decoding schedules a step before the
        previous one is verified, counting all its drafts as accepted.
        """
        return (self.use_async_spec_decode and scheduler_output is not None
                and self._async_spec_prev_num_valid is not None)

    def _async_spec_shift(self, req_ids: list[str], target_bs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per request (padded to target_bs): how far its counts are ahead, on the device.

        A request that ran in the previous step was counted with all drafts it
        verified there accepted; delta = drafts + 1 - valid output tokens of
        that step are the positions it is ahead. Requests that did not run in
        the previous step have exact counts (delta 0). Also returns the valid
        output tokens of each request's last step and the accepted count its
        mamba state resumes with (they differ only with prefix caching, see
        _mamba_spec_boundary_plan), both from _mamba_num_accepted for requests
        that did not run in the previous one. int32 tensors.
        """
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index or {}
        assert self._async_spec_prev_num_drafts is not None and self._async_spec_prev_num_valid is not None
        prev_rows = [prev_req_id_to_index.get(req_id, -1) for req_id in req_ids]
        prev_num_drafts = [int(self._async_spec_prev_num_drafts[row]) if row >= 0 else 0 for row in prev_rows]
        host_num_valid = [self._mamba_num_accepted.get(req_id, 1) for req_id in req_ids]
        pad = target_bs - len(req_ids)
        prev_rows_t = async_h2d_copy(prev_rows + [-1] * pad, dtype=torch.long, device=self.device)
        prev_num_drafts_t = async_h2d_copy(prev_num_drafts + [0] * pad, dtype=torch.int32, device=self.device)
        host_num_valid_t = async_h2d_copy(host_num_valid + [1] * pad, dtype=torch.int32, device=self.device)
        in_prev = prev_rows_t >= 0
        prev_num_valid = self._async_spec_prev_num_valid.index_select(0, prev_rows_t.clamp(min=0))
        num_valid = torch.where(in_prev, prev_num_valid, host_num_valid_t)
        delta = torch.where(in_prev, prev_num_drafts_t + 1 - prev_num_valid, torch.zeros_like(prev_num_valid))
        prev_resume = self._async_spec_prev_resume_valid
        resume_valid = num_valid if prev_resume is None else torch.where(
            in_prev, prev_resume.index_select(0, prev_rows_t.clamp(min=0)), host_num_valid_t)
        return delta, num_valid, resume_valid

    def _async_mamba_spec_load_idxs(self,
                                    req_indices,
                                    target_bs: int,
                                    num_valid: torch.Tensor,
                                    prev_cols: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Mamba2 load slots and conv offsets of a speculative decode step, on the device.

        Like _prepare_mamba_spec_decode_idxs, but the previous step's accepted
        tokens (num_valid: the count each row resumes with, see
        _async_spec_shift) are only known on the device. With prefix caching
        prev_cols are the first columns of the previous step's slots (see
        _mamba_spec_window_cols), else the slots are columns 0..K.
        Returns load [num_groups, target_bs] and conv offsets [target_bs].
        """
        num_slots = 1 + self.speculative_config.num_speculative_tokens
        prev_cols = prev_cols or [0] * len(req_indices)
        groups = self._mamba_spec_group_ids
        candidates = torch.stack([
            self.prepare_mamba_state_idxs(req_indices, [col + t for col in prev_cols], target_bs, groups)
            for t in range(num_slots)
        ],
                                 dim=-1)
        candidates = async_h2d_copy(candidates, device=self.device)
        offsets = (num_valid - 1).clamp(min=0)
        load = candidates.gather(2, offsets.to(torch.long).view(1, -1, 1).expand(candidates.shape[0], -1, 1))
        return load.squeeze(2), offsets.to(torch.int32)

    def _shifted_slot_mapping(self, slot_mapping: torch.Tensor, positions: torch.Tensor, real_tokens: torch.Tensor,
                              block_table: torch.Tensor, num_reqs: int, shift: int, block_size: int) -> torch.Tensor:
        """slot_mapping [batch, num_tokens] with every real token moved shift positions back.

        The first num_reqs rows are decode requests in block_table row order;
        padding tokens keep their dummy slots.
        """
        shifted = (positions - shift).clamp(min=0)
        blocks = torch.full_like(shifted, self._PAD_BLOCK_ID)
        blocks[:num_reqs] = torch.gather(input=block_table, dim=1, index=(shifted[:num_reqs] // block_size))
        blocks.apply_(self._resolve_block)
        variant = slot_mapping.clone()
        variant[real_tokens] = (blocks * block_size + shifted % block_size)[real_tokens].to(variant.dtype)
        return variant

    @staticmethod
    def _shift_paged_attn_buffers(block_usage: torch.Tensor, block_groups: torch.Tensor, block_ends: torch.Tensor,
                                  row_shifts: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Block usage and groups once every row's last position moved back by its shift.

        A row's blocks are full up to its last position, so a block holds its
        end (see get_habana_paged_attn_buffers) minus the shift, at most
        block_size: moving back empties the tail of the last block, or all of
        it. A block left with no tokens leaves its row the way padding does
        (group -1, usage 1); with all of its keys masked, its softmax would be
        NaN, and the block-to-batch matmul would spread that to every row.
        Padding blocks keep their values.
        """
        shifted = block_ends - row_shifts.index_select(0, block_groups.clamp(min=0))
        block_usage = torch.where(block_groups >= 0,
                                  shifted.clamp(min=1, max=block_size).to(block_usage.dtype), block_usage)
        # int32: Gaudi falls back to the CPU for some int64 ops.
        block_groups = torch.where(shifted > 0, block_groups.to(torch.int32), -1).to(block_groups.dtype)
        return block_usage, block_groups

    @staticmethod
    def _as_spec_rows(token_ids: torch.Tensor, num_rows: int, width: int) -> torch.Tensor:
        """The first num_rows rows of sampled tokens as [num_rows, width] int32.

        Speculative decode steps sample rows of width (K + 1) tokens already,
        -1 after the valid ones; other steps sample one token per row.
        """
        if token_ids.dim() == 2 and token_ids.shape[1] == width:
            return token_ids[:num_rows].to(torch.int32)
        rows = token_ids.reshape(-1, 1)[:num_rows].to(torch.int32)
        padding = torch.full((rows.shape[0], width - 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int32, device=rows.device)
        return torch.cat([rows, padding], dim=1)

    def _async_spec_accepted_recorder(
            self, req_id_to_index: dict[str, int]) -> Callable[[list[list[int]], Optional[list[int]]], None]:
        """Callback for a step's async output: records its valid-token counts in _mamba_num_accepted.

        The worker's output thread runs it once the output copy is done, which
        is before the scheduler sees that output and so before a later step
        can need the counts (requests that skip a step, see _async_spec_shift).
        Waiting for the copy on the main thread instead stalls it every step,
        and with it the overlap of async scheduling.
        """
        accepted = self._mamba_num_accepted
        requests = self.requests
        # _update_states drops finished and preempted requests from the mapping in place, on the main thread,
        # while the output thread can be running the callback: it iterates its own copy of the rows.
        rows = list(req_id_to_index.items())

        def record(valid_rows: list[list[int]], resume: Optional[list[int]] = None) -> None:
            for req_id, row in rows:
                if row < len(valid_rows) and req_id in requests:
                    # With prefix caching, the count the state resumes with.
                    accepted[req_id] = max(resume[row] if resume is not None else len(valid_rows[row]), 1)

        return record

    def _reset_async_spec_state(self) -> None:
        """Forget the previous step's results (e.g. those of warmup's dummy requests)."""
        self.input_batch.prev_sampled_token_ids = None
        self.input_batch.prev_req_id_to_index = None
        self._async_spec_prev_num_valid = None
        self._async_spec_prev_num_drafts = None
        self._async_spec_prev_resume_valid = None
        self._async_spec_delta = None
        self._draft_token_ids = None
        self._draft_token_req_ids = None
        self._async_spec_draft_token_ids = None

    def _scatter_async_spec_input_ids(self, token_ids: torch.Tensor, req_ids: list[str], num_tokens: int,
                                      num_tokens_per_req: list[int]) -> None:
        """Put the previous step's results into the decode token ids, on the device.

        token_ids are the flattened [batch * num_tokens, 1] decode rows. For a
        request that ran in the previous step, row 0 gets that step's last
        valid output token and rows 1.. its drafts (_async_spec_draft_token_ids);
        the host only has placeholders for them. Other requests keep the host's
        token ids.
        """
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index or {}
        num_spec = self.speculative_config.num_speculative_tokens
        drafts = self._async_spec_draft_token_ids
        first_dst, first_src, draft_dst, draft_src = [], [], [], []
        for i, req_id in enumerate(req_ids):
            prev_row = prev_req_id_to_index.get(req_id)
            if prev_row is None:
                continue
            first_dst.append(i * num_tokens)
            first_src.append(prev_row)
            if drafts is not None:
                for k in range(num_tokens_per_req[i] - 1):
                    draft_dst.append(i * num_tokens + 1 + k)
                    draft_src.append(prev_row * num_spec + k)
        if not first_dst:
            return
        prev_token_ids = self.input_batch.prev_sampled_token_ids
        assert prev_token_ids is not None and self._async_spec_prev_num_valid is not None
        last_valid = prev_token_ids.gather(1, (self._async_spec_prev_num_valid - 1).clamp(min=0).to(torch.long).view(
            -1, 1)).view(-1)
        flat = token_ids.view(-1)
        flat.index_copy_(
            0, async_h2d_copy(first_dst, dtype=torch.long, device=self.device),
            last_valid.index_select(0, async_h2d_copy(first_src, dtype=torch.long, device=self.device)).to(flat.dtype))
        if draft_dst:
            assert drafts is not None
            flat.index_copy_(
                0, async_h2d_copy(draft_dst, dtype=torch.long, device=self.device),
                drafts.reshape(-1).index_select(0, async_h2d_copy(draft_src, dtype=torch.long,
                                                                  device=self.device)).to(flat.dtype))

    def create_lora_mask(self, input_tokens: torch.Tensor, lora_ids: list[int], is_prompt: bool):
        '''
        This is a helper function to create the mask for lora computations.
        Lora Mask is needed to ensure we match the correct lora weights for the
        for the request.
        For Prompt phase we have
        lora_mask with shape (batch_size * seq_len, max_loras * max_rank)
        lora_logits_mask with shape (batch_size, max_loras * max_rank)
        For Decode phase we have both
        lora_mask and lora_logits_mask with shape
        (batch_size, max_loras * max_rank)
        '''
        lora_mask: torch.Tensor = None
        lora_logits_mask: torch.Tensor = None
        lora_index = 0

        if self.lora_config:
            if is_prompt:
                lora_mask = torch.zeros(
                    input_tokens.shape[0] * input_tokens.shape[1],
                    (self.lora_config.max_loras) *\
                        self.lora_config.max_lora_rank,
                    dtype=self.lora_config.lora_dtype)
                lora_logits_mask = torch.zeros(input_tokens.shape[0],
                                               (self.lora_config.max_loras) * self.lora_config.max_lora_rank,
                                               dtype=self.lora_config.lora_dtype)

                ones = torch.ones(input_tokens.shape[1],
                                  self.lora_config.max_lora_rank,
                                  dtype=self.lora_config.lora_dtype)
                logit_ones = torch.ones(1, self.lora_config.max_lora_rank, dtype=self.lora_config.lora_dtype)

                for i in range(len(lora_ids)):
                    if lora_ids[i] == 0:
                        continue
                    lora_index = self.lora_manager._adapter_manager.\
                        lora_index_to_id.index(lora_ids[i])
                    start_row = i * input_tokens.shape[1]
                    end_row = start_row + input_tokens.shape[1]
                    start_col = lora_index * self.lora_config.max_lora_rank
                    end_col = start_col + self.lora_config.max_lora_rank
                    lora_mask[start_row:end_row, start_col:end_col] = ones
                    lora_logits_mask[i, start_col:end_col] = logit_ones
                lora_mask = lora_mask.to('hpu')
                lora_logits_mask = lora_logits_mask.to('hpu')
            else:
                lora_mask = torch.zeros(input_tokens.shape[0],
                                        (self.lora_config.max_loras) * self.lora_config.max_lora_rank,
                                        dtype=self.lora_config.lora_dtype)
                ones = torch.ones(1, self.lora_config.max_lora_rank, dtype=self.lora_config.lora_dtype)
                for i in range(len(lora_ids)):
                    if lora_ids[i] == 0:
                        continue
                    lora_index = self.lora_manager._adapter_manager.\
                        lora_index_to_id.index(lora_ids[i])
                    start_pos = lora_index * self.lora_config.max_lora_rank
                    end_pos = start_pos + self.lora_config.max_lora_rank
                    lora_mask[i, start_pos:end_pos] = ones
                lora_mask = lora_mask.to('hpu')
                lora_logits_mask = lora_mask

        return lora_mask, lora_logits_mask

    def load_lora_model(self, model: nn.Module, vllm_config: VllmConfig, device: str) -> nn.Module:
        if not supports_lora(model):
            raise ValueError(f"{model.__class__.__name__} does not support LoRA yet.")

        if supports_multimodal(model):
            logger.warning("Regarding multimodal models, vLLM currently "
                           "only supports adding LoRA to language model.")

        # Add LoRA Manager to the Model Runner
        self.lora_manager = LRUCacheWorkerLoRAManager(
            vllm_config,
            device,
            model.embedding_modules,
        )
        return self.lora_manager.create_lora_manager(model, vllm_config)

    def set_active_loras(self, lora_requests: set[LoRARequest], lora_mapping: LoRAMapping) -> None:
        if not self.lora_manager:
            raise RuntimeError("LoRA is not enabled.")
        self.lora_manager.set_active_adapters(lora_requests, lora_mapping)

    def remove_all_loras(self):
        if not self.lora_manager:
            raise RuntimeError("LoRA is not enabled.")
        self.lora_manager.remove_all_adapters()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        if getattr(self, "lora_manager", None) is None:
            raise RuntimeError("LoRA is not enabled. Use --enable-lora to enable LoRA.")
        return self.lora_manager.add_adapter(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        if getattr(self, "lora_manager", None) is None:
            raise RuntimeError("LoRA is not enabled. Use --enable-lora to enable LoRA.")
        return self.lora_manager.remove_adapter(lora_id)

    def list_loras(self) -> set[int]:
        if getattr(self, "lora_manager", None) is None:
            raise RuntimeError("LoRA is not enabled. Use --enable-lora to enable LoRA.")
        return self.lora_manager.list_adapters()

    def pin_lora(self, lora_id: int) -> bool:
        if getattr(self, "lora_manager", None) is None:
            raise RuntimeError("LoRA is not enabled. Use --enable-lora to enable LoRA.")
        return self.lora_manager.pin_adapter(lora_id)

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """
        Generates the KV cache layer config (allocation manager and cache
        layout) of each Attention module in the static forward context.
        Returns:
            A dictionary mapping layer names to their KVCacheLayerConfig.
            Layers that do not need KV cache are not included.
        Raises:
            NotImplementedError: If a layer asks for an allocation policy
                other than full attention or mamba.
        """

        forward_ctx = self.vllm_config.compilation_config.static_forward_context
        block_size = self.vllm_config.cache_config.block_size
        layer_configs: dict[str, KVCacheLayerConfig] = {}
        cache_dtype_str = self.vllm_config.cache_config.cache_dtype

        def _supported(layer_name: str, layer_config: KVCacheLayerConfig) -> KVCacheLayerConfig:
            # The HPU runner allocates full-attention, sliding-window and
            # mamba caches.
            if not issubclass(layer_config.manager_cls, (FullAttentionManager, SlidingWindowManager, MambaManager)):
                raise NotImplementedError(f"Layer {layer_name} needs a {layer_config.manager_cls.__name__} KV cache "
                                          "manager; the HPU model runner supports only full attention, sliding "
                                          "window and mamba.")
            return layer_config

        for layer_name, attn_module in forward_ctx.items():
            kv_sharing_target_layer_name = getattr(attn_module, 'kv_sharing_target_layer_name', None)
            if kv_sharing_target_layer_name is not None:
                from vllm.model_executor.layers.attention.attention import validate_kv_sharing_target
                try:
                    validate_kv_sharing_target(
                        layer_name,
                        kv_sharing_target_layer_name,
                        forward_ctx,
                    )
                    self.shared_kv_cache_layers[layer_name] = kv_sharing_target_layer_name
                except Exception as e:
                    logger.error("KV sharing validation failed for %s -> %s: %s", layer_name,
                                 kv_sharing_target_layer_name, e)
                continue
            if isinstance(attn_module, MoERunner):
                continue

            # TODO: Support other attention modules, e.g., sliding window,
            # cross-attention
            if isinstance(attn_module, MambaBase):
                layer_config = attn_module.get_kv_cache_config(self.vllm_config)
                if layer_config is not None:
                    layer_configs[layer_name] = _supported(layer_name, layer_config)
            elif isinstance(attn_module, Attention):
                if attn_module.attn_type == AttentionType.DECODER:
                    if getattr(attn_module, 'sliding_window', None) is not None and \
                            self._sliding_window_kv_storage:
                        # Interleaved sliding-window layers keep only their
                        # window's KV blocks in storage: the SlidingWindowManager
                        # group frees blocks once they fall entirely below the
                        # window (upstream semantics, issue #1832), and the
                        # worker reads/writes through the group's own block
                        # table (see _get_sliding_window_group_id).
                        layer_configs[layer_name] = SlidingWindowManager.layer_config(
                            AttentionSpec(block_size=block_size,
                                          num_kv_heads=attn_module.num_kv_heads,
                                          head_size=attn_module.head_size,
                                          dtype=self.kv_cache_dtype),
                            sliding_window=attn_module.sliding_window)
                    else:
                        # Full-length storage: the previous behavior, kept for
                        # full-attention layers, for uniform sliding-window
                        # models, and when window storage is off.
                        layer_configs[layer_name] = FullAttentionManager.layer_config(
                            AttentionSpec(block_size=block_size,
                                          num_kv_heads=attn_module.num_kv_heads,
                                          head_size=attn_module.head_size,
                                          dtype=self.kv_cache_dtype))
                elif attn_module.attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
                    # encoder-only attention does not need KV cache.
                    continue
                elif attn_module.attn_type == AttentionType.ENCODER_DECODER:
                    raise NotImplementedError
                else:
                    raise ValueError(f"Unknown attention type: {attn_module.attn_type}")
            elif isinstance(attn_module, MLAAttention):
                if layer_name in layer_configs:
                    continue
                layer_configs[layer_name] = FullAttentionManager.layer_config(
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=attn_module.head_size,
                        dtype=self.kv_cache_dtype,
                        cache_dtype_str=cache_dtype_str,
                    ))
            elif isinstance(attn_module, AttentionLayerBase):
                layer_config = attn_module.get_kv_cache_config(self.vllm_config)
                if layer_config is not None:
                    layer_configs[layer_name] = _supported(layer_name, layer_config)

        return layer_configs

    def _apply_transferred_mrope_position_delta(self, req_state: CachedRequestState) -> None:
        """On a P/D decode instance, apply the M-RoPE delta the prefill instance reported for a prompt whose
        multimodal inputs never reached this instance (for example one started with --language-model-only)."""
        if any(f.modality != "prompt_embeds" for f in req_state.mm_features):
            return
        delta = get_transferred_mrope_position_delta(self.vllm_config, req_state.sampling_params)
        if delta is None:
            return
        # Past the last media item the positions advance by one per token from index + delta. Tokens before it
        # arrive as KV and are never read; clamp so none is negative.
        assert req_state.mrope_positions is not None
        req_state.mrope_positions = (req_state.mrope_positions + delta).clamp_(min=0)
        req_state.mrope_position_delta = delta

    def _take_mrope_position_deltas(self) -> dict[str, int] | None:
        """The M-RoPE deltas recorded since the last KVConnectorOutput, for the next one.

        Called by every KVConnectorOutput the runner builds: the async and sync outputs of sample_tokens and
        _non_last_pp_rank_output.
        """
        deltas, self._mrope_position_deltas = self._mrope_position_deltas, {}
        return deltas or None

    def _update_states(self, scheduler_output: "SchedulerOutput") -> bool:
        """Update the cached states and the persistent batch with the scheduler
        output.

        The updated states are used by the `_prepare_inputs` function to create
        the input GPU tensors for the model.

        The SamplingMetadata is updated and copied to the GPU if there is a
        new/resumed/paused/finished request in the batch.
        """
        # Changes left by a step that did not sample, so they are not merged with this step's.
        self.input_batch.update_logitsprocs()
        # A preempted request is dropped like a finished one and comes back as a new request whose
        # prefill_token_ids carry its outputs so far (the Model Runner V2 contract). Keep its seeded
        # generator so the resumed request continues the same random stream.
        preempted_req_ids = scheduler_output.preempted_req_ids or set()
        dropped_req_ids = scheduler_output.finished_req_ids | preempted_req_ids
        if self._pp_mamba_pending:
            self._pp_settle_mamba_spec_steps(scheduler_output)
        for req_id in dropped_req_ids:
            req_state = self.requests.pop(req_id, None)
            self._pending_placeholder_repair.pop(req_id, None)
            self._pp_fed_drafts.pop(req_id, None)
            self._pp_mamba_pending.pop(req_id, None)
            # Speculative decoding's Mamba2 state slots: a resumed request computes its state again, from a
            # prefix cache hit if there is one (as upstream's cleanup_mamba_state_idx).
            self._mamba_num_accepted.pop(req_id, None)
            self._mamba_state_col.pop(req_id, None)
            # A request both preempted and finished in this step (e.g. aborted after a cache reset) is finished.
            if req_id in scheduler_output.finished_req_ids:
                self._preempted_generators.pop(req_id, None)
            elif req_state is not None and req_state.generator is not None:
                self._preempted_generators[req_id] = req_state.generator
        # A dropped request may come back in this same step; its previous-step row must not be scattered into it.
        if self.input_batch.prev_req_id_to_index is not None:
            for req_id in dropped_req_ids:
                self.input_batch.prev_req_id_to_index.pop(req_id, None)
        if (self.use_async_spec_decode and self._mamba_spec_decode
                and len(self._mamba_num_accepted) > 2 * len(self.requests) + 64):
            # The output thread can record a request that finished meanwhile.
            for req_id in list(self._mamba_num_accepted):
                if req_id not in self.requests:
                    self._mamba_num_accepted.pop(req_id, None)

        # Remove the finished requests from the persistent batch.
        # NOTE(woosuk): There could be an edge case where finished_req_ids and
        # scheduled_req_ids overlap. This happens when a request is aborted and
        # then resubmitted with the same ID. In this case, we treat them as two
        # distinct requests - clearing the cached states for the first request
        # and handling the second as a new request.
        removed_req_indices: list[int] = []
        for req_id in dropped_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            if req_index is not None:
                removed_req_indices.append(req_index)
            if req_id in self.input_batch.req_type:
                del self.input_batch.req_type[req_id]

        # Free the cached encoder outputs.
        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self.encoder_cache.pop(mm_hash, None)

        # Remove the unscheduled requests from the persistent batch.
        # NOTE(woosuk): The unscheduled requests are either preempted requests
        # or running requests that are not scheduled in this step. We remove
        # them from the persistent batch but keep their cached states since
        # they will be scheduled again sometime in the future.
        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        unscheduled_req_ids = cached_req_ids - scheduled_req_ids
        # NOTE(woosuk): The persistent batch optimization assumes that
        # consecutive batches contain mostly the same requests. If batches
        # have low request overlap (e.g., alternating between two distinct
        # sets of requests), this optimization becomes very inefficient.
        for req_id in unscheduled_req_ids:
            req_index = self.input_batch.remove_request(req_id)
            assert req_index is not None
            removed_req_indices.append(req_index)
            # Async scheduling: the request's last sampled id is still a -1 placeholder. Keep the step's CPU
            # copy to splice it in when the request is scheduled again; do not sync here, the copy may be
            # in flight. With async speculative decoding the list does not hold that step's tokens at all yet
            # (see _repair_skipped_spec_request), so keep it in any case.
            output_token_ids = self.requests[req_id].output_token_ids
            if (self.use_async_scheduling and self._last_async_copy is not None
                    and (self.use_async_spec_decode or (output_token_ids and output_token_ids[-1] == -1))):
                sampled_token_ids_cpu, copy_ready_event, req_id_to_row = self._last_async_copy
                self._pending_placeholder_repair[req_id] = (sampled_token_ids_cpu, copy_ready_event,
                                                            req_id_to_row.get(req_id))

        # Free GDN compact base-slots for finished requests ONLY.
        # IMPORTANT: Do NOT free slots for unscheduled (temporarily paused
        # or preempted) requests — they may be rescheduled later with
        # retained blocks and num_computed_tokens > 0, so the GDN state
        # in the old slot must remain valid.  Truly preempted requests
        # will re-prefill (has_initial_states=False) and overwrite the
        # state in-place; they are freed when they eventually finish.
        # IMPORTANT: finished_req_ids is a set[str].  With spawn-based
        # multiprocessing each worker gets a different PYTHONHASHSEED,
        # so set iteration order differs across TP ranks.  We must sort
        # to keep _gdn_slot_free_list identical on every rank.
        # Slot bookkeeping exists only in the non-prefix-caching mode; with
        # prefix caching the rows mirror the block table (no slots to free).
        if self._compact_gdn_group_ids and not self.use_prefix_caching:
            for req_id in sorted(scheduler_output.finished_req_ids):
                base_slot = self._gdn_req_to_base_slot.pop(req_id, None)
                if base_slot is not None:
                    self._gdn_slot_free_list.append(base_slot)
                else:
                    logger.warning("GDN_COMPACT free finished req=%s has NO slot! "
                                   "Possible leak.", req_id)

        req_ids_to_add: list[str] = []
        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            sampling_params = new_req_data.sampling_params
            pooling_params = new_req_data.pooling_params
            # A request preempted and re-admitted in the same step (reset_prefix_cache) was removed above; this
            # only guards against a stale row left by anything else.
            if req_id in self.input_batch.req_id_to_index:
                req_index = self.input_batch.remove_request(req_id)
                assert req_index is not None
                removed_req_indices.append(req_index)
            generator = self._preempted_generators.pop(req_id, None)
            if generator is None and sampling_params and \
                sampling_params.sampling_type == SamplingType.RANDOM_SEED:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(sampling_params.seed)
            if pooling_params:
                assert (task := pooling_params.task) is not None, ("You did not set `task` in the API")

                model = cast(VllmModelForPooling, self.model)
                to_update = model.pooler.get_pooling_updates(task)
                assert to_update is not None, (f"{pooling_params.task=} is not supported by the model")
                to_update.apply(pooling_params)

            self.requests[req_id] = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                mm_features=new_req_data.mm_features,
                sampling_params=sampling_params,
                pooling_params=pooling_params,
                generator=generator,
                block_ids=new_req_data.block_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                # Non-empty only for a request resumed after preemption.
                output_token_ids=list(new_req_data.prefill_token_ids[new_req_data.prompt_len:]),
                lora_request=new_req_data.lora_request,
            )

            # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
            if self.uses_mrope:
                self.requests[req_id].mrope_positions, \
                    self.requests[req_id].mrope_position_delta = \
                    self.model.model.get_mrope_input_positions(
                        self.requests[req_id].prompt_token_ids,
                        self.requests[req_id].mm_features
                )
                self._apply_transferred_mrope_position_delta(self.requests[req_id])
                delta = self.requests[req_id].mrope_position_delta
                if self._reports_mrope_position_deltas and delta is not None:
                    self._mrope_position_deltas[req_id] = int(delta)

            req_ids_to_add.append(req_id)
        # Update the states of the running/resumed requests.
        is_last_rank = get_pp_group().is_last_rank
        req_data = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]
            # Every step moves a request past where its last step started, a draft rejection included, so not
            # getting there means a KV-load failure rolled it back. The scheduler discarded the output of the steps
            # since, so the sampled ids kept for a skipped step are not its outputs.
            if num_computed_tokens <= req_state.num_computed_tokens:
                self._pending_placeholder_repair.pop(req_id, None)
            req_state.num_computed_tokens = num_computed_tokens

            if not is_last_rank:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker.
                new_token_ids = req_data.new_token_ids[i]
                # The drafts the last stage accepted in the previous step are computed but not sent: they come first.
                fed_drafts = self._pp_fed_drafts.pop(req_id, None)
                if fed_drafts:
                    num_accepted = min(num_computed_tokens - req_state.num_tokens, len(fed_drafts))
                    if num_accepted > 0:
                        req_state.output_token_ids.extend(fed_drafts[:num_accepted])
                # Add the sampled token(s) from the previous step (if any).
                # This doesn't include "unverified" tokens like spec tokens.
                num_new_tokens = (num_computed_tokens + len(new_token_ids) - req_state.num_tokens)
                if num_new_tokens == 1:
                    # Avoid slicing list in most common case.
                    req_state.output_token_ids.append(new_token_ids[-1])
                elif num_new_tokens > 0:
                    req_state.output_token_ids.extend(new_token_ids[-num_new_tokens:])

            # Update the block IDs.
            if new_block_ids is not None:
                # Append the new blocks to the existing block IDs.
                for block_ids, new_ids in zip(req_state.block_ids, new_block_ids):
                    block_ids.extend(new_ids)

            req_index = self.input_batch.req_id_to_index.get(req_id)
            # After a sync KV-load failure the scheduler discards the failed step's sampled token; drop it here too,
            # or it becomes the next input token and stays in the output.
            num_output_tokens = req_data.num_output_tokens[i]
            if is_last_rank and num_output_tokens < len(req_state.output_token_ids):
                del req_state.output_token_ids[num_output_tokens:]
                if req_index is not None:
                    # The request's own prompt length: the row's num_prompt_tokens may already include outputs.
                    num_tokens = req_state.num_prompt_tokens + num_output_tokens
                    self.input_batch.num_tokens_no_spec[req_index] = num_tokens
                    self.input_batch.num_tokens[req_index] = num_tokens
            # The failure also rolled num_computed_tokens back. As add_request does for a resumed request, count the
            # known outputs as prompt, so that only the chunk reaching the end samples a token. Sync only: under async
            # scheduling sampled ids are not in token_ids_cpu, and the rollback drops every output since the failed
            # step, which was the request's first, so the row already counts what is left as prompt.
            if (req_index is not None and not self.use_async_scheduling
                    and num_computed_tokens < req_state.num_tokens - 1
                    and self.input_batch.num_prompt_tokens[req_index] < req_state.num_tokens):
                self.input_batch.num_prompt_tokens[req_index] = req_state.num_tokens
                self.input_batch._invalidate_prompt_token_ids_cache()
            if req_index is None:
                # The request is running but was not scheduled in the previous step, so it must be added again.
                # Under async scheduling its last sampled id may still be a -1 placeholder: it is this step's
                # input token, so splice in the real id from that step's CPU copy.
                if self.use_async_spec_decode and is_last_rank:
                    self._repair_skipped_spec_request(req_id, req_state.output_token_ids, req_data.num_output_tokens[i])
                else:
                    self._repair_skipped_request_placeholder(req_id, req_state.output_token_ids)
                if self.use_async_scheduling and is_last_rank:
                    self._check_readded_request_inputs(req_id, req_state, num_computed_tokens)
                req_ids_to_add.append(req_id)
                continue

            if self.use_async_spec_decode and is_last_rank:
                self._mirror_scheduled_output_count(req_state, req_index, req_data.num_output_tokens[i])

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = (num_computed_tokens)
            if new_block_ids is not None:
                self.input_batch.block_table.append_row(new_block_ids, req_index)

            # For the last rank, we don't need to update the token_ids_cpu
            # because the sampled tokens are already cached.
            if not is_last_rank:
                # Add new_token_ids to token_ids_cpu.
                start_token_index = num_computed_tokens
                end_token_index = num_computed_tokens + len(new_token_ids)
                self.input_batch.token_ids_cpu[req_index, start_token_index:end_token_index] = new_token_ids
                self.input_batch.num_tokens_no_spec[req_index] = end_token_index
                # NOTE(woosuk): `num_tokens` here may include spec decode tokens
                self.input_batch.num_tokens[req_index] = end_token_index
            self._write_scheduled_spec_tokens(req_id, req_index, scheduler_output)

        # Check if the batch has changed. If not, we can skip copying the
        # sampling metadata from CPU to GPU.
        batch_changed = len(removed_req_indices) > 0 or len(req_ids_to_add) > 0

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        removed_req_indices = sorted(removed_req_indices, reverse=True)
        for req_id in req_ids_to_add:
            req_state = self.requests[req_id]
            req_index = removed_req_indices.pop() if removed_req_indices else None
            req_index = self.input_batch.add_request(req_state, req_index)
            # A request re-added after a skipped step can have drafts, and so can a new one with one token left
            # to compute, which the scheduler pads to 1 + K tokens with -1 drafts.
            self._write_scheduled_spec_tokens(req_id, req_index, scheduler_output)

        # Allocate GDN compact base-slots for newly added requests.
        # Non-prefix-caching mode only: with prefix caching the state rows
        # mirror the block table, so there is nothing to allocate per request.
        if self._compact_gdn_group_ids and not self.use_prefix_caching:
            for req_id in req_ids_to_add:
                if req_id not in self._gdn_req_to_base_slot:
                    base_slot = self._gdn_slot_free_list.pop()
                    self._gdn_req_to_base_slot[req_id] = base_slot
                    logger.debug("GDN_COMPACT alloc req=%s base_slot=%d free_list_len=%d", req_id, base_slot,
                                 len(self._gdn_slot_free_list))

        # Condense the batched states if there are empty indices.
        if removed_req_indices:
            self.input_batch.condense(removed_req_indices)

        if batch_changed:
            self.input_batch.refresh_sampling_metadata()
        return batch_changed

    def _write_scheduled_spec_tokens(self, req_id: str, req_index: int, scheduler_output: "SchedulerOutput") -> None:
        """Write the drafts scheduled for verification after the request's last real token.

        The model reads its input ids from this row, and the rejection sampler
        takes the drafts from them. Under async speculative decoding the ids
        are the scheduler's -1 placeholders; _scatter_async_spec_input_ids
        replaces them for requests that ran in the previous step, and a -1 left
        in place is rejected. Idempotent: num_tokens is set, not incremented.
        """
        spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(req_id, ())
        if not spec_token_ids:
            return
        start_index = self.input_batch.num_tokens_no_spec[req_index]
        end_index = start_index + len(spec_token_ids)
        assert end_index <= self.max_model_len, (f"Request {req_id} has {len(spec_token_ids)} drafts after "
                                                 f"{start_index} tokens, past max_model_len {self.max_model_len}.")
        self.input_batch.token_ids_cpu[req_index, start_index:end_index] = spec_token_ids
        # NOTE(woosuk): `num_tokens` here may include spec tokens.
        self.input_batch.num_tokens[req_index] = end_index
        if not get_pp_group().is_last_rank:
            self._pp_fed_drafts[req_id] = list(spec_token_ids)

    @staticmethod
    def _check_readded_request_inputs(req_id: str, req_state: CachedRequestState, num_computed_tokens: int) -> None:
        """Refuse a re-added request whose tokens to compute are not all known.

        Under async scheduling the re-added row is built from the output list, which must reach past
        num_computed_tokens with real ids. A KV-load failure that rolled num_computed_tokens back over older -1
        placeholders breaks that, and a list shorter than the KV cache would read past the row. The scheduler no
        longer sends all_token_ids, so neither can be repaired here, and the row would feed a stale or -1 token.
        With more than the next input left to compute, add_request counts every known token as prompt, and the
        penalty prompt tensor does not mask -1, so then no output may be a placeholder at all.
        """
        num_tokens = req_state.num_prompt_tokens + len(req_state.output_token_ids)
        if num_tokens <= num_computed_tokens:
            raise RuntimeError(f"Request {req_id} resumes at position {num_computed_tokens}, past its {num_tokens} "
                               "known tokens.")
        if -1 in req_state.output_token_ids[max(num_computed_tokens - req_state.num_prompt_tokens, 0):]:
            raise RuntimeError(f"Request {req_id} resumes with a -1 placeholder inside the tokens to compute.")
        if num_computed_tokens < num_tokens - 1 and -1 in req_state.output_token_ids:
            raise RuntimeError(f"Request {req_id} resumes with a -1 placeholder among the tokens it re-adds as prompt.")

    def _repair_skipped_request_placeholder(self, req_id: str, output_token_ids: list[int]) -> None:
        """Splice the real id over the trailing -1 of a request re-added after a skipped step.

        Rare path (a running request left out of a step), so the sync on the copy-ready event is acceptable;
        the copy has normally finished long before.
        """
        pending = self._pending_placeholder_repair.pop(req_id, None)
        if not output_token_ids or output_token_ids[-1] != -1:
            return
        if pending is None:
            raise RuntimeError(f"Request {req_id} resumes with a -1 placeholder as its input token and no sampled "
                               "id to repair it from.")
        sampled_token_ids_cpu, copy_ready_event, row = pending
        if row is not None:
            copy_ready_event.synchronize()
            splice_placeholders(output_token_ids, sampled_token_ids_cpu[row].tolist())
        if output_token_ids[-1] == -1:
            raise RuntimeError(f"Request {req_id} has no sampled id for its -1 placeholder.")
        self.num_skipped_placeholder_repairs += 1

    def _async_spec_prev_num_slots(self) -> Optional[list[int]]:
        """Async speculative decoding: per row of the previous step, the output tokens the scheduler counted for it
        as placeholders, 1 + its drafts (see splice_placeholders); None otherwise."""
        if not self.use_async_spec_decode or self._async_spec_prev_num_drafts is None:
            return None
        return (self._async_spec_prev_num_drafts + 1).tolist()

    def _mirror_scheduled_output_count(self, req_state: CachedRequestState, req_index: int,
                                       num_output_tokens: int) -> None:
        """Async speculative decoding: give a running request as many outputs as the scheduler counts.

        The scheduler counts outputs it has not seen yet as placeholders, and
        the last step's drafts as accepted; update_async_output_token_ids
        splices the real ids over the placeholders when penalties need them.
        The row then holds the request's own prompt and those outputs. Its
        num_prompt_tokens is no base for that: for a request resumed after
        preemption it also counts the outputs from before (see
        InputBatch.add_request).
        """
        output_token_ids = req_state.output_token_ids
        if len(output_token_ids) > num_output_tokens:
            del output_token_ids[num_output_tokens:]
        else:
            output_token_ids.extend([-1] * (num_output_tokens - len(output_token_ids)))
        num_tokens = req_state.num_prompt_tokens + num_output_tokens
        self.input_batch.num_tokens_no_spec[req_index] = num_tokens
        self.input_batch.num_tokens[req_index] = num_tokens

    def _repair_skipped_spec_request(self, req_id: str, output_token_ids: list[int], num_output_tokens: int) -> None:
        """_repair_skipped_request_placeholder for async speculative decoding.

        A step's output can be several tokens (the accepted drafts and the bonus token), while the runner's list
        mirrors the scheduler's count as of the request's last step (see _update_states): it holds one placeholder
        per token of the step before that one, drafts included, and nothing for the last step. The scheduler's
        count now covers the last step too, with only real tokens, so the list becomes that long: the last step's
        valid ids at its end, older tokens as they are (an unknown one stays a -1, as for a plain request).
        """
        pending = self._pending_placeholder_repair.pop(req_id, None)
        new_ids: list[int] = []
        if pending is not None and pending[2] is not None:
            sampled_token_ids_cpu, copy_ready_event, row = pending
            copy_ready_event.synchronize()
            new_ids = sampled_token_ids_cpu[row].tolist()
            if -1 in new_ids:
                new_ids = new_ids[:new_ids.index(-1)]
        num_older = num_output_tokens - len(new_ids)
        if num_older < 0:
            raise RuntimeError(f"Request {req_id} resumes with {num_output_tokens} output tokens, fewer than the "
                               f"{len(new_ids)} its last step sampled.")
        if len(output_token_ids) > num_older:
            del output_token_ids[num_older:]
        else:
            output_token_ids.extend([-1] * (num_older - len(output_token_ids)))
        output_token_ids.extend(new_ids)
        if new_ids:
            self.num_skipped_placeholder_repairs += 1

    def _extract_mm_kwargs(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> BatchedTensorInputs:
        if self.is_multimodal_raw_input_supported:  # noqa: SIM102
            if scheduler_output:
                mm_kwargs = list[MultiModalKwargsItem]()
                for req in scheduler_output.scheduled_new_reqs:
                    req_mm_kwargs = req.mm_kwargs
                    if not isinstance(req_mm_kwargs, list):
                        req_mm_kwargs = list(req_mm_kwargs)
                    mm_kwargs.extend(req_mm_kwargs)

                # Input all modalities at once
                mm_kwargs_combined: BatchedTensorInputs = {}
                for _, _, mm_kwargs_group in group_and_batch_mm_kwargs(
                        mm_kwargs,
                        device=self.device,
                        pin_memory=self.pin_memory,
                ):
                    mm_kwargs_combined.update(mm_kwargs_group)

                return mm_kwargs_combined

        return {}

    # source: vllm/v1/worker/gpu_model_runner.py at vLLM b46907cce0 (file removed upstream)
    def _execute_mm_encoder(self, scheduler_output: "SchedulerOutput", req_ids: list[str]):
        # Batch the multi-modal inputs.
        mm_kwargs = list[tuple[str, MultiModalKwargsItem]]()
        # List of tuple (mm_hash, pos_info)
        mm_hashes_pos = list[tuple[str, PlaceholderRange]]()
        if self.is_kimi_k3:
            # The scheduler dedups identical mm_hash values within a step, so the payload of an item may be
            # held by another request of the step. Encode only items overlapping the tokens scheduled here.
            payloads: dict[str, Any] = {}
            for req_id, input_ids in scheduler_output.scheduled_encoder_inputs.items():
                req_state = self.requests.get(req_id)
                if req_state is None:
                    continue
                for input_id in input_ids:
                    feature = req_state.mm_features[input_id]
                    if feature.data is not None:
                        payloads.setdefault(feature.identifier, feature)
            step_items = {}
            for req_id in req_ids:
                req_state = self.requests[req_id]
                computed = req_state.num_computed_tokens
                end = computed + scheduler_output.num_scheduled_tokens[req_id]
                for mm_feature in req_state.mm_features:
                    mm_hash = mm_feature.identifier
                    if mm_hash in self.encoder_cache or mm_hash in step_items:
                        continue
                    pos_info = mm_feature.mm_position
                    if pos_info.offset >= end or pos_info.offset + pos_info.length <= computed:
                        continue
                    source = mm_feature if mm_feature.data is not None else payloads.get(mm_hash)
                    if source is not None:
                        step_items[mm_hash] = source
            for mm_hash, mm_feature in step_items.items():
                mm_kwargs.append((mm_feature.modality, mm_feature.data))
                mm_hashes_pos.append((mm_hash, mm_feature.mm_position))
        else:
            for req_id in req_ids:
                req_state = self.requests[req_id]

                for mm_feature in req_state.mm_features:
                    mm_hash = mm_feature.identifier
                    if mm_hash in self.encoder_cache:
                        continue
                    # A span fully covered by computed (e.g. prefix-cached) tokens is
                    # never gathered, and the scheduler strips its pixel payload
                    # (strip_covered_mm_data), so there is nothing to encode.
                    pos_info = mm_feature.mm_position
                    if mm_feature.data is None or pos_info.offset + pos_info.length <= req_state.num_computed_tokens:
                        continue
                    mm_kwargs.append((mm_feature.modality, mm_feature.data))
                    mm_hashes_pos.append((mm_hash, mm_feature.mm_position))

        if not mm_kwargs:
            return

        # Batch mm inputs as much as we can: if a request in the batch has
        # multiple modalities or a different modality than the previous one,
        # we process it separately to preserve item order.

        # NOTE: The encoder outputs are cached by mm_hash and fetched
        # during _gather_mm_embeddings, so the ordering here does not need
        # to match the request order in the prefill batch.

        # FIXME(ywang96): This is a hacky way to deal with multiple modalities
        # in the same batch while still being able to benefit from batching
        # multimodal inputs. The proper solution should be reordering the
        # encoder outputs.
        encoder_outputs = []
        for _, num_items, mm_kwargs_group in group_and_batch_mm_kwargs(
                mm_kwargs,
                device=self.device,
                pin_memory=self.pin_memory,
        ):
            # Run the encoder.
            # `curr_group_outputs` is either of the following:
            # 1. A tensor of shape (num_items, feature_size, hidden_size)
            # in case feature_size is fixed across all multimodal items.
            # 2. A list or tuple (length: num_items) of tensors, each of shape
            # (feature_size, hidden_size) in case the feature size is dynamic
            # depending on the input multimodal items.
            curr_group_outputs = self.model.embed_multimodal(**mm_kwargs_group)

            sanity_check_mm_encoder_outputs(
                curr_group_outputs,
                expected_num_items=num_items,
            )

            for output in curr_group_outputs:
                encoder_outputs.append(output)

        # NOTE: Encoder outputs are cached by mm_hash and fetched in
        # _gather_mm_embeddings, so reordering is not necessary.

        # Cache the encoder outputs.
        for (mm_hash, pos_info), output in zip(
                mm_hashes_pos,
                encoder_outputs,
        ):
            is_embed = pos_info.is_embed
            if is_embed is not None and self.is_kimi_k3:
                # Device bool-mask indexing has a data-dependent shape the graph compiler cannot build.
                positions = torch.nonzero(is_embed.cpu(), as_tuple=True)[0]
                if output.shape[0] != positions.numel():
                    raise ValueError(f"Encoder output has {output.shape[0]} rows but is_embed selects "
                                     f"{positions.numel()} positions (mm_hash={mm_hash}).")
                positions = positions.to(output.device)
                placeholders = output.new_full((is_embed.shape[0], output.shape[-1]), fill_value=torch.nan)
                self.encoder_cache[mm_hash] = placeholders.index_copy_(0, positions, output)
                continue
            if is_embed is not None:
                is_embed = is_embed.to(device=output.device)

            if is_embed is None:
                scattered_output = output
            else:
                placeholders = output.new_full(
                    (is_embed.shape[0], output.shape[-1]),
                    fill_value=torch.nan,
                )
                placeholders[is_embed] = output
                scattered_output = placeholders

            self.encoder_cache[mm_hash] = scattered_output

    # modified from: vllm/v1/worker/gpu_model_runner.py at vLLM b46907cce0 (file removed upstream)
    def _gather_mm_embeddings(
        self,
        scheduler_output: "SchedulerOutput",
        req_ids: list[str],
        shift_computed_tokens: int = 0,
        total_num_scheduled_tokens: Optional[int] = None,
        padded_seq_len: Optional[int] = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        total_num_scheduled_tokens = total_num_scheduled_tokens or scheduler_output.total_num_scheduled_tokens

        mm_embeds = list[torch.Tensor]()
        is_mm_embed = self.is_mm_embed.cpu
        is_mm_embed[:total_num_scheduled_tokens] = False

        req_start_idx = 0
        for batch_row, req_id in enumerate(req_ids):
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            req_state = self.requests[req_id]
            num_computed_tokens = \
                req_state.num_computed_tokens + shift_computed_tokens
            for mm_feature in req_state.mm_features:
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                # The encoder output is needed if the two ranges overlap:
                # [num_computed_tokens,
                #  num_computed_tokens + num_scheduled_tokens) and
                # [start_pos, start_pos + num_encoder_tokens)
                if start_pos >= num_computed_tokens + num_scheduled_tokens:
                    # The encoder output is not needed in this step.
                    break
                if start_pos + num_encoder_tokens <= num_computed_tokens:
                    # The encoder output is already processed and stored
                    # in the decoder's KV cache.
                    continue

                start_idx = max(num_computed_tokens - start_pos, 0)
                end_idx = min(num_computed_tokens - start_pos + num_scheduled_tokens, num_encoder_tokens)
                assert start_idx < end_idx
                curr_embeds_start, curr_embeds_end = (pos_info.get_embeds_indices_in_range(start_idx, end_idx))
                # If there are no embeddings in the current range, we skip
                # gathering the embeddings.
                if curr_embeds_start == curr_embeds_end:
                    continue
                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.get(mm_hash, None)
                assert encoder_output is not None,\
                      f"Encoder cache miss for {mm_hash}."
                encoder_output = self.encoder_cache[mm_hash]

                if (is_embed := pos_info.is_embed) is not None:
                    is_embed = is_embed[start_idx:end_idx]
                    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
                else:
                    mm_embeds_item = encoder_output[start_idx:end_idx]

                sliced_output = encoder_output[start_idx:end_idx]
                if is_embed is not None and self.is_kimi_k3:
                    positions = torch.nonzero(is_embed.cpu(), as_tuple=True)[0].to(sliced_output.device)
                    mm_embeds_item = sliced_output.index_select(0, positions)
                else:
                    mm_embeds_item = sliced_output if is_embed is None else sliced_output[is_embed]

                # For 2D padded batches, compute position in the
                # flattened [batch_size * padded_seq_len] layout.
                if padded_seq_len is not None:
                    req_start_pos = (batch_row * padded_seq_len + start_pos - num_computed_tokens)
                else:
                    req_start_pos = (req_start_idx + start_pos - num_computed_tokens)
                if is_embed is None:
                    is_mm_embed[req_start_pos + start_idx:req_start_pos + end_idx] = True
                else:
                    is_mm_embed[req_start_pos + start_idx:req_start_pos + end_idx] |= is_embed

                # Only whole mm items are processed
                mm_embeds.append(mm_embeds_item)
            if padded_seq_len is None:
                req_start_idx += num_scheduled_tokens

        # Convert bool tensor to index tensor for merge embedding statically if optimized mm
        if self.uses_mrope:
            is_mm_embed_index = torch.nonzero(is_mm_embed[:total_num_scheduled_tokens], as_tuple=True)[0]
            # Bounds validation on CPU
            if len(is_mm_embed_index) > 0 and is_mm_embed_index.max() >= total_num_scheduled_tokens:
                raise ValueError(f"Index {is_mm_embed_index.max()} exceeds tensor size {total_num_scheduled_tokens}")
            is_mm_embed = is_mm_embed_index.to(self.device)
        else:
            is_mm_embed = self.is_mm_embed.copy_to_gpu(total_num_scheduled_tokens)
        return mm_embeds, is_mm_embed

    def _build_image_seg_ids(self, req_ids: list[str], target_bs: int, target_seq: int) -> Optional[torch.Tensor]:
        """Build a [target_bs, target_seq] segment-id map for the Gemma4 image mask.

        Entry is 0 for non-image tokens and k (>=1) for the k-th image of that
        request. A per-image id rather than a boolean is what lets the mask
        forbid image-A <-> image-B attention; ids only need to be distinct
        within a row. Columns mirror ``_gather_mm_embeddings``: absolute
        position ``p`` maps to ``p - num_computed_tokens``.
        """
        seg = torch.zeros(target_bs, target_seq, dtype=torch.int32, device='cpu')
        found = False
        for batch_row, req_id in enumerate(req_ids):
            if req_id == DP_DUMMY_PREFILL_REQ_ID:
                # DP dummy row: no request, no images; its row stays 0.
                continue
            req_state = self.requests[req_id]
            num_computed_tokens = req_state.num_computed_tokens
            for k, mm_feature in enumerate(req_state.mm_features, start=1):
                # use_bidirectional_attention == "vision": audio spans stay
                # causal. Reachable -- 26B/31B ship an audio tower.
                if mm_feature.modality == "audio":
                    continue
                pos_info = mm_feature.mm_position
                col_lo = pos_info.offset - num_computed_tokens
                col_hi = col_lo + pos_info.length
                lo = max(col_lo, 0)
                hi = min(col_hi, target_seq)
                if lo >= hi:
                    continue
                is_embed = pos_info.is_embed
                if is_embed is not None:
                    # is_embed is indexed relative to the start of the mm span.
                    sub = is_embed[lo - col_lo:hi - col_lo]
                    idx = torch.nonzero(sub, as_tuple=True)[0] + lo
                    seg[batch_row, idx] = k
                else:
                    seg[batch_row, lo:hi] = k
                found = True
        if not found:
            return None
        return async_h2d_copy(seg, device=self.device)

    def _get_model_mm_inputs(
        self,
        token_ids: torch.Tensor,
        total_num_scheduled_tokens: Optional[int],
        scheduler_output: "SchedulerOutput",
        req_ids: list[str],
    ) -> tuple[torch.Tensor | None, dict[str, Any] | None]:
        inputs_embeds = None
        model_mm_kwargs = None
        # Later pipeline stages start from the previous stage's hidden states, not from embeddings.
        if self.supports_mm_inputs and self.is_first_pp_rank:
            # Run the multimodal encoder if any.
            with self.profiler.record_event('internal', 'prepare_input_encoders'):
                self._execute_mm_encoder(scheduler_output, req_ids)

            # For 2D padded prefill batches (batch_size > 1), compute
            # total token positions across the padded layout and pass
            # padded_seq_len so _gather_mm_embeddings can map positions
            # correctly.
            padded_seq_len = None
            effective_total_tokens = total_num_scheduled_tokens
            if token_ids.ndim == 2 and token_ids.shape[0] > 1:
                padded_seq_len = token_ids.shape[-1]
                effective_total_tokens = (token_ids.shape[0] * token_ids.shape[1])

            mm_embeds, is_mm_embed = self._gather_mm_embeddings(scheduler_output,
                                                                req_ids,
                                                                total_num_scheduled_tokens=effective_total_tokens,
                                                                padded_seq_len=padded_seq_len)
            # TODO: Only get embeddings for valid token_ids. Ignore token_ids[<pad_idxs>] # noqa
            # This may require moving multimodal input preps into _prepare_inputs,        # noqa
            # to avoid padding issues.
            htorch.core.mark_step()
            if (self.is_kimi_k3 or self.attn_backend_name == 'HPUAttentionBackendV1') and \
                token_ids.ndim == 2 and token_ids.shape[0] == 1:
                token_ids = token_ids.squeeze(0)
            inputs_embeds = self.model.embed_input_ids(
                token_ids,
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )

            model_mm_kwargs = self._extract_mm_kwargs(scheduler_output)

        return inputs_embeds, model_mm_kwargs

    @property
    def is_first_pp_rank(self) -> bool:
        return get_pp_group().is_first_rank

    @property
    def is_last_pp_rank(self) -> bool:
        return get_pp_group().is_last_rank

    def get_model(self) -> torch.nn.Module:
        assert self.model is not None
        # Without regional compilation self.model is torch.compile(HpuModelAdapter).
        model = getattr(self.model, "_orig_mod", self.model)
        if isinstance(model, HpuModelAdapter):
            return model.model
        return model

    def is_decoder_only(self, req_id) -> bool:
        return bool(req_id in self.input_batch.req_type and \
            self.input_batch.req_type[req_id] == "decode")

    def _get_model_type(self) -> Optional[str]:
        """
        Safely extract the model type from vllm_config.

        Returns:
            The model type string if available, None otherwise.
        """
        if (self.vllm_config is not None and self.vllm_config.model_config is not None
                and self.vllm_config.model_config.hf_config is not None):

            return self.vllm_config.model_config.hf_config.model_type
        return None

    def _get_num_decodes(self, scheduler_output: "SchedulerOutput") -> int:
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0
        #TODO: remove later

        num_decodes = 0
        for i in range(num_reqs):
            req_id = self.input_batch.req_ids[i]
            assert req_id is not None
            if self._is_prompt(i, scheduler_output):
                continue
            num_decodes += 1
        return num_decodes

    def _is_prompt(self, req_idx: int, scheduler_output: "SchedulerOutput") -> bool:
        req_id = self.input_batch.req_ids[req_idx]
        num_computed_tokens = int(self.input_batch.num_computed_tokens_cpu[req_idx])
        num_prompt_tokens = int(self.input_batch.num_prompt_tokens[req_idx])
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens.get(req_id)

        num_decode_tokens = 1 if spec_decode_tokens is None else len(spec_decode_tokens) + 1
        is_prompt = num_computed_tokens < num_prompt_tokens  # normal prompt
        is_prompt = is_prompt or num_scheduled_tokens > num_decode_tokens  # maybe preempted prompt
        is_prompt = is_prompt and not self.is_decoder_only(req_id)

        return is_prompt

    def _get_prompts_and_decodes(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> PromptDecodeInfo:
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0
        #TODO: remove later

        requests_type = {}
        requests = None
        if scheduler_output.kv_connector_metadata:
            if isinstance(scheduler_output.kv_connector_metadata, NixlConnectorMetadata):
                for req in scheduler_output.kv_connector_metadata.reqs_to_save:
                    requests_type[req] = 'prefill'
                for req in scheduler_output.kv_connector_metadata.reqs_to_recv:
                    requests_type[req] = 'decode'
                requests = scheduler_output.kv_connector_metadata.reqs_to_save | \
                            scheduler_output.kv_connector_metadata.reqs_to_recv
            elif isinstance(scheduler_output.kv_connector_metadata, OffloadingConnectorMetadata):
                store_reqs = {job.req_id for job in scheduler_output.kv_connector_metadata.store_jobs.values()}
                load_reqs = {job.req_id for job in scheduler_output.kv_connector_metadata.load_jobs.values()}
                for req in store_reqs:
                    requests_type[req] = "prefill"
                for req in load_reqs:
                    requests_type[req] = "decode"
                requests = store_reqs | load_reqs
            elif isinstance(scheduler_output.kv_connector_metadata, MultiKVConnectorMetadata):
                for i, metadata in enumerate(scheduler_output.kv_connector_metadata.metadata):
                    if isinstance(metadata, NixlConnectorMetadata) and (metadata.reqs_to_save or metadata.reqs_to_recv):
                        for req in metadata.reqs_to_save:
                            requests_type[req] = 'prefill'
                        for req in metadata.reqs_to_recv:
                            requests_type[req] = 'decode'
                        requests = metadata.reqs_to_save | metadata.reqs_to_recv
                    elif isinstance(metadata, OffloadingConnectorMetadata) and (metadata.store_jobs
                                                                                or metadata.load_jobs):
                        store_reqs = {job.req_id for job in metadata.store_jobs.values()}
                        load_reqs = {job.req_id for job in metadata.load_jobs.values()}
                        for req in store_reqs:
                            requests_type[req] = "prefill"
                        for req in load_reqs:
                            requests_type[req] = "decode"
                        requests = store_reqs | load_reqs
            else:
                requests = scheduler_output.kv_connector_metadata.requests
        # Traverse decodes first
        decode_req_ids = []
        num_computed_tokens_decode = []
        for i in range(num_reqs):
            req_id = self.input_batch.req_ids[i]
            assert req_id is not None
            # P case assigment
            if requests is not None and req_id not in self.input_batch.req_type:
                for request in requests:
                    if request == req_id:
                        self.input_batch.req_type[req_id] = requests_type[req_id]
                        break

            if self._is_prompt(i, scheduler_output):
                break

            # When spec-decode is not configured, a decode request with more
            # than 1 scheduled token is a resumed/catch-up request that must
            # be processed via the prefill (prompt) path instead. After
            # ensure_multi_token_decodes_last these requests are sorted to the
            # end of the decode region so the break here is correct.
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            if num_scheduled_tokens > 1 and \
                    not self.vllm_config.speculative_config:
                break

            # This is decode
            # NOTE(chendi): To support spec decode,
            # we don't assume num_scheduled_tokens == 1.
            decode_req_ids.append(req_id)
            num_computed_tokens = self.input_batch.num_computed_tokens_cpu[i]
            num_computed_tokens_decode.append(int(num_computed_tokens + 1))

        if self.profiler.enabled:
            self.profiler_counter_helper.capture_decode_seq_stats(num_computed_tokens_decode)

        # Traverse prompts
        prompt_req_ids = []
        prompt_scheduled_tokens = []
        for i in range(len(decode_req_ids), num_reqs):
            req_id = self.input_batch.req_ids[i]
            assert req_id is not None

            num_computed_tokens = self.input_batch.num_computed_tokens_cpu[i]
            num_prompt_tokens = self.input_batch.num_prompt_tokens[i]
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]

            # Prompt traversal must follow the exact same predicate used above
            # to partition decode vs prompt requests, including preempted
            # prompt / catch-up cases handled by `_is_prompt()`.
            assert self._is_prompt(i, scheduler_output), (f"Unexpected at prompt-traversal req_id={req_id} idx={i}: "
                                                          f"computed={num_computed_tokens}, "
                                                          f"prompt={num_prompt_tokens}, "
                                                          f"scheduled={num_scheduled_tokens}")
            # NOTE(kzawora): In preempted sequences, num_output_tokens can be > 0, and still be a valid prefill

            prompt_req_ids.append(req_id)
            prompt_scheduled_tokens.append(int(num_scheduled_tokens))

        return PromptDecodeInfo(prompt_req_ids, decode_req_ids, prompt_scheduled_tokens)

    def _generate_req_id_output_token_ids_lst(self,
                                              request_ids: Optional[list[str]] = None,
                                              pad_to: Optional[int] = None,
                                              logits_reqs=None):
        req_id_output_token_ids: dict[str, list[int]] = \
            {req_id: req.output_token_ids
                for req_id, req in self.requests.items()}
        if request_ids is not None:
            req_id_output_token_ids = {req_id: req_id_output_token_ids[req_id] for req_id in request_ids}
        req_id_output_token_ids_lst = list(req_id_output_token_ids.items())
        if logits_reqs and len(req_id_output_token_ids_lst) > len(logits_reqs):
            # Merged prefill case: remove requests without logits
            req_id_output_token_ids_lst = [r for r in req_id_output_token_ids_lst if r[0] in logits_reqs]
        else:
            if pad_to is not None and len(req_id_output_token_ids_lst) > 0:
                while len(req_id_output_token_ids_lst) < pad_to:
                    req_id_output_token_ids_lst.append(req_id_output_token_ids_lst[0])
        return req_id_output_token_ids_lst

    def _prepare_sampling(self,
                          batch_changed: bool,
                          request_ids: Union[None, list[str]] = None,
                          pad_to: Optional[int] = None,
                          logits_reqs=None,
                          spec_decode: bool = False) -> SamplingMetadata:
        # Create the sampling metadata.
        req_id_output_token_ids_lst = \
            self._generate_req_id_output_token_ids_lst(request_ids, \
                                                       pad_to, logits_reqs)
        sampling_metadata = self.input_batch.make_selective_sampling_metadata(
            req_id_output_token_ids_lst,
            skip_copy=not batch_changed,
            spec_decode=spec_decode,
            discarded_rows=set(self.invalid_req_indices) if self.use_async_scheduling else ())
        return sampling_metadata

    def _thinking_budget_args(self) -> dict[str, Any]:
        """InputBatch arguments for thinking_token_budget, the same for every input batch the runner builds."""
        spec = self.vllm_config.speculative_config
        return {
            "reasoning_config": self.vllm_config.reasoning_config,
            "num_spec_tokens": spec.num_speculative_tokens if spec is not None else 0,
        }

    def get_habana_paged_attn_buffers(self,
                                      block_tables,
                                      slot_mapping,
                                      batch_size,
                                      block_size=None,
                                      force_non_contiguous=False,
                                      with_block_ends=False):
        """Build paged attention buffers for decode.

        Args:
            force_non_contiguous: If True, use non-contiguous mode even when
                use_contiguous_pa is enabled. Required for sliding window blocks
                which have scattered block IDs that don't work with contiguous PA's
                slice-based fetch.
            with_block_ends: Also return, per block, the tokens of its row up
                to the end of that block (the usage of every block is that,
                clamped to [0, block_size]). Lets the device shift a row's last
                position (async speculative decoding).
        """
        block_size = self.attn_block_size if block_size is None else block_size
        last_block_usage = [slot[0] % block_size + 1 for slot in slot_mapping]
        block_groups = [[i] * len(bt) for i, bt in enumerate(block_tables)]
        block_usage = [[block_size] * (len(bt) - 1) + [lbu] for bt, lbu in zip(block_tables, last_block_usage) if bt]
        block_ends = [[(len(bt) - 1 - b) * block_size + lbu for b in range(len(bt))]
                      for bt, lbu in zip(block_tables, last_block_usage) if bt] if with_block_ends else []
        block_list = flatten(block_tables)
        block_groups = flatten(block_groups)
        block_usage = flatten(block_usage)
        assert len(block_list) == len(block_groups)
        assert len(block_list) == len(block_usage)

        padding_fn = None
        block_bucket_size: int
        use_contiguous = self.use_contiguous_pa and not force_non_contiguous
        if use_contiguous:
            actual_blocks_needed = max(block_list) + 1 if block_list else 0

            block_bucket_size = \
                self.bucketing_manager.find_decode_bucket(batch_size,
                                                          actual_blocks_needed)[2]
            block_bucket_size += self.get_dp_padding(block_bucket_size)
            block_bucket_size = max(block_bucket_size, actual_blocks_needed)
            # After a model stash-restore the KV cache may be reinitialized with
            # fewer blocks than the bucket table was built for.  Cap so that
            # block_bucket_size never exceeds the allocated KV cache size
            # (PAD_BLOCK_ID + 1 = total_blocks including the pad block), which
            # keeps narrow()/shape checks in flat_pa valid and prevents OOB reads.
            kv_total_blocks = self._PAD_BLOCK_ID + 1
            if block_bucket_size > kv_total_blocks:
                # Fail fast if actual requests need more blocks than are
                # allocated.
                if actual_blocks_needed > kv_total_blocks:
                    raise RuntimeError(f"actual_blocks_needed ({actual_blocks_needed}) "
                                       f"exceeds total KV blocks ({kv_total_blocks}). "
                                       "The KV cache is under-provisioned for the current "
                                       "batch; cannot proceed safely after stash-restore.")
                if not getattr(self, '_block_bucket_cap_warned', False):
                    logger.warning(
                        "block_bucket_size (%d) exceeds total KV blocks "
                        "(%d); capping to prevent OOB after stash-restore. "
                        "This is expected on a model swap with a smaller "
                        "KV cache.", block_bucket_size, kv_total_blocks)
                    self._block_bucket_cap_warned = True
                block_bucket_size = kv_total_blocks

            indices: list[Any]
            indices = [None] * block_bucket_size
            for i, bid in enumerate(block_list):
                indices[bid] = i

            def padding_fn(tensor, pad_value):
                return gather_list(tensor, indices, pad_value)
        else:
            block_bucket_size = \
                self.bucketing_manager.find_decode_bucket(batch_size,
                                                          len(block_list))[2]
            block_bucket_size += self.get_dp_padding(block_bucket_size)

            def padding_fn(tensor, pad_value):
                return pad_list(tensor, block_bucket_size, itertools.repeat(pad_value))

        block_list = padding_fn(block_list, self._PAD_BLOCK_ID)
        block_groups = padding_fn(block_groups, -1)
        block_usage = padding_fn(block_usage, 1)

        block_list = torch.tensor(block_list, dtype=torch.long, device='cpu')
        block_groups = torch.tensor(block_groups, dtype=torch.long, device='cpu')
        block_usage = torch.tensor(block_usage, dtype=self.model_config.dtype, device='cpu')
        if with_block_ends:
            block_ends = torch.tensor(padding_fn(flatten(block_ends), 1), dtype=torch.int32, device='cpu')
            return block_list, block_groups, block_usage, block_ends
        return block_list, block_groups, block_usage

    def _align_and_pad_mrope_positions(self, req_ids: list[str], context_lens: list[int], query_lens: list[int],
                                       bucketing: tuple[int, int], padding_gen: int) -> torch.Tensor:
        target_bs, target_len = bucketing
        # M-RoPE always has 3 spatial axes; requests are laid out sequentially
        # along the token dimension regardless of batch size.
        total_len = target_bs * target_len
        out_shape = (3, total_len)

        mrope_position_tensor = torch.full(out_shape, padding_gen, dtype=torch.int32, device='cpu')
        dst_start = 0
        dst_end = dst_start
        for b_idx, req_id in enumerate(req_ids):
            cl = int(context_lens[b_idx])
            qsl = int(query_lens[b_idx])

            if req_id == DP_DUMMY_PREFILL_REQ_ID:
                # DP padding row: no request behind it, so text-only positions (same on all axes).
                mp = torch.arange(cl + qsl, dtype=torch.int32).expand(3, -1)
            else:
                req = self.requests[req_id]
                assert req.mrope_positions is not None
                mp = req.mrope_positions

            mp_total = int(mp.size(1))
            remain = max(0, mp_total - cl)

            if remain >= qsl:
                # normal case: fully within precomputed prompt mrope positions
                input_mrope_position = mp[:, cl:cl + qsl]
            else:
                # problem case: need to stitch (prompt tail) + (generated tail) mrope positions
                prompt_part = mp[:, cl:mp_total]
                extra = qsl - remain

                delta = getattr(req, "mrope_position_delta", None)
                if delta is None:
                    raise RuntimeError(f"MROPE needs extension beyond prompt but mrope_position_delta is None: "
                                       f"req_id={req_id} cl={cl} qsl={qsl} mp_total={mp_total} remain={remain}")

                # generate mrope positions for the extra using delta. They start at the first scheduled token past
                # the prompt: a resumed request's computed tokens can already reach past it.
                extra_pos = MRotaryEmbedding.get_next_input_positions(
                    mrope_position_delta=int(delta),
                    context_len=max(cl, mp_total),
                    seq_len=cl + qsl,
                )

                # One list per axis, so the shape is already (3, extra). Never transpose: with extra == 3 the
                # shape alone cannot tell the layouts apart.
                extra_part = torch.as_tensor(extra_pos, dtype=torch.int32, device=prompt_part.device)
                if tuple(extra_part.shape) != (3, extra):
                    raise RuntimeError(f"Unexpected extra_part shape: {tuple(extra_part.shape)}")

                input_mrope_position = torch.cat([prompt_part, extra_part], dim=1)

            dst_end = dst_start + qsl
            mrope_position_tensor[:, dst_start:dst_end] = input_mrope_position.to(mrope_position_tensor.device,
                                                                                  non_blocking=True)

            # Update dst_start depending on if pos_ids of requests are meant to be adjacent # noqa 501
            if target_bs == 1:
                dst_start = dst_end
            else:
                dst_start += target_len
        return mrope_position_tensor

    def _bucketize_merged_prompt(self, seq_lens, num_blocks):
        seq = sum(seq_lens)
        num_blocks = sum(num_blocks)
        seq = self.bucketing_manager.find_prompt_bucket(1, seq, num_blocks)[1]
        num_blocks = round_up(num_blocks, 32)
        return (1, seq, num_blocks)

    def _bucketize_2d_prompt(self, seq_lens, num_blocks):
        bs = len(seq_lens)
        if bs > self.max_prefill_batch_size:
            raise BucketingFailedException
        seq = max(seq_lens)
        num_blocks = max(num_blocks) if len(num_blocks) > 0 else 0
        bs, seq, num_blocks = self.bucketing_manager.find_prompt_bucket(bs, seq, num_blocks)
        return (bs, seq, num_blocks)

    def _get_prompt_bucketing_fn(self):
        if self.use_merged_prefill:
            return self._bucketize_merged_prompt
        else:
            return self._bucketize_2d_prompt

    def _kimi_prefill_merge_enabled(self) -> bool:
        # Kimi-K3 KDA/MLA prefill supports padded [bs, T] batches when there is no history;
        # merged prefill flattens to bs=1 while state indices stay per request.
        return bool(gaudi_envs.HPU_KIMI_PREFILL_MERGE and self.is_kimi_k3 and not self.use_prefix_caching
                    and not self.use_merged_prefill)

    def _can_merge_prefill_contents(self, lhs, rhs):
        # Mamba/hybrid models require single-request prefill batches on HPU: the
        # mamba2 prefill path is built around single-sequence chunks (see the
        # "Chunks contain tokens from a *single* sequence only" invariant in
        # _form_prefill_batch). Merging >=2 co-scheduled fresh prefills breaks
        # that invariant in two ways:
        #   * with prefix caching, _form_prefill_batch asserts
        #     len(contents.req_ids) == 1 and the merged batch trips it;
        #   * without prefix caching, granite_causal_conv1d_fn asserts
        #     padded_batch == 1 and the merged batch trips it downstream.
        # Neither is prefix-caching-specific, so gate on the model type, not on
        # use_prefix_caching (which would also wrongly block merges for plain
        # attention models that CAN merge under prefix caching).
        # Exception: Kimi-K3 without prefix caching and merged prefill, behind HPU_KIMI_PREFILL_MERGE.
        if self.num_mamba_like_layers > 0 and not self._kimi_prefill_merge_enabled():
            return False
        # --- Logic to handle chunked prefill/prefix caching for HPU ---
        # 1. Check basic states of LHS (accumulated batch) and RHS (incoming request).
        # lhs_is_not_empty: Check if the accumulated batch actually contains any requests.
        # lhs_has_history: Check if any request in the accumulated batch has a non-zero context (history).
        lhs_is_not_empty = len(lhs.context_lens) > 0
        lhs_has_history = any(length > 0 for length in lhs.context_lens)

        # 2. Check if RHS (the incoming request) has context_len > 0 (history).
        rhs_has_history = any(length > 0 for length in rhs.context_lens)

        # 3. Apply merging restrictions based on history states:

        # Condition A: If the accumulated batch is not empty, we cannot append a request that has history.
        # This implies that a request with history (e.g., prefix caching hit) must start as a new batch.
        if lhs_is_not_empty and rhs_has_history:
            return False

        # Condition B: If the accumulated batch already contains requests with history,
        # we cannot append *any* new request (regardless of whether RHS has history or not).
        # This locks the batch once it contains history (likely for decode phase or chunked prefill).
        if lhs_has_history:
            return False

        combined_num_tokens = lhs.get_num_tokens() + rhs.get_num_tokens()
        bucketing_fn = self._get_prompt_bucketing_fn()
        try:
            target_bs, target_seq, target_blocks = bucketing_fn(combined_num_tokens, [])
        except BucketingFailedException:
            return False
        target_bs, target_seq, target_blocks = bucketing_fn(combined_num_tokens, [])
        return target_bs <= self.max_prefill_batch_size and\
            target_bs * target_seq <= self.max_num_tokens

    def _get_attention_group_id_for_hybrid(self):
        if len(self.kv_cache_config.kv_cache_groups) == 0:
            return 0
        if self.num_mamba_like_layers == 0 and not self._sliding_window_kv_storage:
            return 0
        if self.num_mamba_like_layers == 0:
            # Interleaved sliding-window models: the base block tables and
            # slot mappings follow the full-attention group; the sliding
            # layers read and write through their own group's table
            # (_get_sliding_window_group_id).
            for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
                if _is_full_attn_group(group):
                    return gid
            return 0

        # A pipeline stage can hold none of a group's layers; the whole model's groups keep the ids.
        groups = self.kv_cache_config.global_kv_cache_groups or self.kv_cache_config.kv_cache_groups
        for gid, group in enumerate(groups):
            if isinstance(next(iter(group.kv_cache_specs.values())), AttentionSpec):
                return gid

    def _get_sliding_window_group_id(self):
        """Group id of the sliding-window attention group when window-sized
        KV storage is active, else ``None``."""
        if not self._sliding_window_kv_storage:
            return None
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            if _is_sliding_attn_group(group):
                return gid
        return None

    def _get_sliding_window_group_ids(self):
        """Group ids of EVERY sliding-window attention group when window-sized
        KV storage is active, else ``[]``.

        Upstream's n:1 grouping splits the sliding layers of a skewed
        interleaved model (e.g. 5 sliding : 1 full) into several
        single-purpose groups, each with its own block table ids. The window
        metadata then carries per-group slot/id tensors and every sliding
        layer routes through its own group (see the by-group fields on
        HPUAttentionMetadataV1)."""
        if not self._sliding_window_kv_storage:
            return []
        return [gid for gid, group in enumerate(self.kv_cache_config.kv_cache_groups) if _is_sliding_attn_group(group)]

    def _extract_prefill_batch_contents(self, num_prefills, num_decodes, num_scheduled_tokens, warmup=False):
        # DECODES are the first num_decodes REQUESTS.
        # PREFILLS are the next num_reqs - num_decodes REQUESTS.
        num_reqs = num_prefills + num_decodes
        block_table_cpu_tensor = self.input_batch.block_table[
            self._get_attention_group_id_for_hybrid()].get_cpu_tensor()
        sliding_gid = self._get_sliding_window_group_id()
        sliding_block_table_cpu = (self.input_batch.block_table[sliding_gid].get_cpu_tensor()
                                   if sliding_gid is not None else None)
        # Every sliding group's own table when the sliding layers span several
        # groups (upstream n:1 grouping at a skewed layer ratio): the metadata
        # then routes each layer's window reads/writes through its own rows.
        sliding_block_tables_by_group = None
        sliding_group_ids = self._get_sliding_window_group_ids()
        if len(sliding_group_ids) > 1:
            sliding_block_tables_by_group = [
                self.input_batch.block_table[gid].get_cpu_tensor() for gid in sliding_group_ids
            ]
        all_batch_contents = [BatchContents()]

        for batch_idx in range(num_decodes, num_reqs):
            req_id = self.input_batch.req_ids[batch_idx]
            seq_num_computed_tokens = self.input_batch.num_computed_tokens_cpu[batch_idx]
            seq_num_scheduled_tokens = num_scheduled_tokens[batch_idx]

            token_ids = self.input_batch.token_ids_cpu[batch_idx, seq_num_computed_tokens:seq_num_computed_tokens +
                                                       seq_num_scheduled_tokens].tolist()

            num_blocks = round_up(seq_num_computed_tokens + seq_num_scheduled_tokens,
                                  self.attn_block_size) // self.attn_block_size
            blocks = block_table_cpu_tensor[batch_idx, :num_blocks].tolist()
            if not warmup:
                blocks = [self._resolve_block(b) for b in blocks]
            sliding_blocks: list[int] = []
            if sliding_block_table_cpu is not None:
                # Retained window rows of the sliding group's own table:
                # columns 0..L-1 in order (freed blocks pop from the front),
                # trailing zeros are never-used columns.
                sw_row_cap = (self.sliding_window // self.attn_block_size + 1 +
                              round_up(seq_num_scheduled_tokens, self.attn_block_size) // self.attn_block_size + 1)
                sw_row_cap = min(sw_row_cap, sliding_block_table_cpu.shape[1])
                sliding_blocks = _trim_trailing_null_blocks(sliding_block_table_cpu[batch_idx, :sw_row_cap].tolist())
                if not warmup:
                    sliding_blocks = [self._resolve_block(b) for b in sliding_blocks]
            sliding_blocks_by_group: list[list[int]] = []
            if sliding_block_tables_by_group is not None:
                group_row_cap = (self.sliding_window // self.attn_block_size + 1 +
                                 round_up(seq_num_scheduled_tokens, self.attn_block_size) // self.attn_block_size + 1)
                for tbl in sliding_block_tables_by_group:
                    cap = min(group_row_cap, tbl.shape[1])
                    rows = _trim_trailing_null_blocks(tbl[batch_idx, :cap].tolist())
                    if not warmup:
                        rows = [self._resolve_block(b) for b in rows]
                    sliding_blocks_by_group.append(rows)
            #NOTE(kzawora): In non-preemption scenario,
            # self.input_batch.num_prompt_tokens[batch_idx] == self.input_batch.num_tokens[batch_idx].
            # In preemption scenario num_tokens will also include the tokens emitted before preemption
            num_prompt_tokens = self.input_batch.num_prompt_tokens[batch_idx]
            if self.use_async_scheduling:
                # NOTE(tianmu-li): align behavior of incomplete prompt with gpu_model_runner
                # Async scheduling keeps one row per request; a chunk that does not finish its prompt gets one and
                # its token is discarded. Sync scheduling has nothing to discard it, so such a chunk samples nothing.
                if seq_num_computed_tokens + seq_num_scheduled_tokens - num_prompt_tokens + 1 < 1:
                    num_output_logits = 1
                    self.invalid_req_indices.append(batch_idx)
                else:
                    num_output_logits = seq_num_computed_tokens + seq_num_scheduled_tokens - num_prompt_tokens + 1
            else:
                num_output_logits = max(0, seq_num_computed_tokens + seq_num_scheduled_tokens - num_prompt_tokens + 1)
            # Sample only the last position. A request recomputing past its prompt would otherwise get a row per
            # position: appended to its output, or, under async scheduling, shifting every later request's row.
            num_output_logits = min(num_output_logits, 1)
            # Drafts scheduled with a recompute are not verified on this path: sample after the last real token, so
            # the scheduler counts every draft as rejected.
            num_spec_tokens = int(self.input_batch.num_tokens[batch_idx] -
                                  self.input_batch.num_tokens_no_spec[batch_idx])
            last_position = seq_num_scheduled_tokens - num_spec_tokens
            logits_positions = list(range(last_position - num_output_logits, last_position))

            new_batch_contents = BatchContents(
                req_ids=[req_id],
                token_ids=[token_ids],
                context_lens=[seq_num_computed_tokens],
                prompt_lens=[num_prompt_tokens],
                blocks=[blocks],
                sliding_blocks=[sliding_blocks],
                sliding_blocks_by_group=([sliding_blocks_by_group]
                                         if sliding_block_tables_by_group is not None else []),
                logits_positions=[logits_positions],
            )
            if self._can_merge_prefill_contents(all_batch_contents[-1], new_batch_contents):
                merge_contents(all_batch_contents[-1], new_batch_contents)
            else:
                all_batch_contents.append(new_batch_contents)

        num_real_prefill_batches = 0
        for content in all_batch_contents:
            if len(content.req_ids) > 0:
                num_real_prefill_batches += 1

        num_pad_across_dp = self.get_dp_padding(num_real_prefill_batches)
        return all_batch_contents, num_pad_across_dp

    def _make_attn_bias(self, context_slot_groups, token_groups):
        """Merged-prefill attention bias. ``context_slot_groups`` holds one group id per context slot (-1 = not
        context of any request), so a context that ends inside a block hides the rest of that block."""
        dtype = self.dtype
        is_causal = True  # TODO: add support for non-causal tasks
        context_groups = torch.tensor(context_slot_groups, device='cpu', dtype=torch.int16)
        context_len = context_groups.size(-1)
        token_groups = torch.tensor(token_groups, device='cpu', dtype=torch.int16)
        num_queries = token_groups.size(-1)
        seq_groups = torch.cat([context_groups, token_groups], dim=-1)
        attn_mask = seq_groups.unflatten(-1, (1, -1)) != token_groups.unflatten(-1, (-1, 1))
        if is_causal:
            causal_mask = torch.ones(num_queries, num_queries, device='cpu', dtype=torch.bool)
            causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0)
            attn_mask[:, :, context_len:].logical_or_(causal_mask)
        attn_mask = attn_mask.to(dtype).masked_fill_(attn_mask, -math.inf)

        return attn_mask.unflatten(0, (1, -1))

    def _form_prefill_batch(self, contents):
        if len(contents.req_ids) == 0:
            return PrefillInputData()

        token_ids = contents.token_ids
        req_ids = contents.req_ids
        query_lens = [len(tids) for tids in contents.token_ids]
        context_lens = contents.context_lens
        if self.profiler.enabled:
            self.profiler_counter_helper.capture_prompt_seq_stats(query_lens, context_lens)

        token_positions = [list(range(cl, cl + ql)) for cl, ql in zip(context_lens, query_lens)]

        # Use attn_block_size for KV cache slot addressing so that the
        # slot indices match the InputBatch block_table which is keyed
        # by kernel_block_size (= attn_block_size on HPU).  self.block_size
        # may be larger for hybrid models after page-size unification.
        slot_block_size = self.attn_block_size
        block_assignment = [[divmod(pos, slot_block_size) for pos in positions] for positions in token_positions]

        token_slots = [[blocks[bi] * slot_block_size + bo for bi, bo in assignment]
                       for blocks, assignment in zip(contents.blocks, block_assignment)]
        token_groups = [[i] * len(tid) for i, tid in enumerate(token_ids)]
        window_token_slots = None
        window_token_slots_by_group = None
        window_context_blocks_raw_by_group = None
        if self._get_sliding_window_group_id() is not None:
            # Sliding layers write their KV through the sliding group's own
            # window-sized rows; out-of-window and absent rows keep -1, the
            # token_slots padding convention (masked on insert).
            window_token_slots = []
            chunk_ends = [cl + ql for cl, ql in zip(context_lens, query_lens)]
            for positions, srows, chunk_end in zip(token_positions, contents.sliding_blocks, chunk_ends):
                window_token_slots.append(
                    sliding_window_slot_ids(srows, positions, slot_block_size, chunk_end, pad_slot_id=-1))
            if contents.sliding_blocks_by_group:
                # Multiple sliding groups: each group's write slots come from
                # its own window rows (same positions, own block ids).
                # Transpose scheduler's [request][group] to [group][request]
                # to match consumer hpu_attn:hpu_attn.py:632
                # (window_slot_mapping_by_group[group]) and decode path.
                window_token_slots_by_group = [[
                    sliding_window_slot_ids(rows_per_group[g], positions, slot_block_size, chunk_end, pad_slot_id=-1)
                    for positions, chunk_end, rows_per_group in zip(
                        token_positions, chunk_ends, contents.sliding_blocks_by_group)
                ] for g in range(len(contents.sliding_blocks_by_group[0]))]
        # num_context_blocks for block_table indexing uses attn_block_size
        # (matches kernel_block_size / InputBatch).
        num_context_blocks = [round_up(ctx_len, slot_block_size) // slot_block_size for ctx_len in context_lens]
        context_blocks: list = [blocks[:num] for blocks, num in zip(contents.blocks, num_context_blocks)]
        num_context_blocks = [len(b) for b in context_blocks]
        context_groups = [[i] * b for i, b in enumerate(num_context_blocks)]
        sliding_window_rows = self._get_sliding_window_group_id() is not None
        if self.interleaved_sliding_window and (sliding_window_rows or self._get_model_type() == "gemma4"):
            # Keep one extra block: a `sliding_window`-token window that ends at an
            # arbitrary (non-block-aligned) context boundary straddles
            # `sliding_window // block_size + 1` blocks.
            # Dropping it would silently mask real in-window tokens for
            # chunked prefill with a non-block-aligned context_len.
            sliding_block_size = self.sliding_window // self.attn_block_size + 1
            if sliding_window_rows:
                # Window-sized storage: the sliding group's own (window-sized)
                # block table is the gather frame; fall back to the legacy
                # full-table trim when no rows were extracted (warmup/dummy).
                window_context_blocks_raw = [
                    srows[-sliding_block_size:] if srows else blocks[-sliding_block_size:]
                    for srows, blocks in zip(contents.sliding_blocks, context_blocks)
                ]
            else:
                window_context_blocks_raw = [blocks[-sliding_block_size:] for blocks in context_blocks]
            # Multiple sliding groups: the same tail-window frame per group,
            # from each group's own rows (own block ids).
            window_context_blocks_raw_by_group = None
            if contents.sliding_blocks_by_group:
                window_context_blocks_raw_by_group = [[
                    (rows_per_group[g][-sliding_block_size:]
                     if rows_per_group and rows_per_group[g] else blocks[-sliding_block_size:])
                    for rows_per_group, blocks in zip(contents.sliding_blocks_by_group, context_blocks)
                ] for g in range(len(contents.sliding_blocks_by_group[0]))]
        # Bucketing uses self.block_size so that file-based buckets
        # (generated at the original block_size) continue to match.
        bucketing_ctx_blocks = [round_up(ctx_len, self.block_size) // self.block_size for ctx_len in context_lens]
        target_bs, target_seq, target_blocks = self._get_prompt_bucketing_fn()(query_lens, bucketing_ctx_blocks)
        # target_blocks is in self.block_size units (from the bucket file).
        # Scale to attn_block_size units so context_blocks padding matches the
        # block_table entries which use kernel_block_size = attn_block_size.
        if self.attn_block_size != self.block_size:
            target_blocks = bucket_ctx_to_kernel_blocks(target_blocks, self.block_size, self.attn_block_size)

        target_bs += self.get_dp_padding(target_bs)
        target_seq += self.get_dp_padding(target_seq)
        target_blocks += self.get_dp_padding(target_blocks)

        # NOTE: If model does not support multimodal inputs, we pad here.
        # For models with multimodal support, we may want to get embeddings
        # for the valid tokens before padding.
        # This would require getting multimodal input embeddings here as well
        token_ids = align_and_pad(contents.token_ids, (target_bs, target_seq), itertools.repeat(-1))
        # Update query_lens and context_lens after padding
        query_lens.extend([0] * (target_bs - len(query_lens)))
        context_lens.extend([0] * (target_bs - len(context_lens)))

        # If the model uses M-RoPE, we need to fill
        # and pad the M-RoPE positions for the scheduled prefill tokens
        if self.uses_mrope:
            token_positions = self._align_and_pad_mrope_positions(
                contents.req_ids,
                context_lens,
                query_lens,
                (target_bs, target_seq),
                -1,
            )

        else:
            token_positions = align_and_pad(token_positions, (target_bs, target_seq), itertools.repeat(-1))
        token_slots = align_and_pad(token_slots, (target_bs, target_seq), itertools.repeat(-1))
        if window_token_slots is not None:
            window_token_slots = align_and_pad(window_token_slots, (target_bs, target_seq), itertools.repeat(-1))
        if window_token_slots_by_group is not None:
            window_token_slots_by_group = [
                align_and_pad(wts, (target_bs, target_seq), itertools.repeat(-1)) for wts in window_token_slots_by_group
            ]
        token_groups = align_and_pad(token_groups, (target_bs, target_seq), itertools.repeat(-1))
        if self.use_merged_prefill:
            # Context slots per request, in block order; slots past the context length belong to no request.
            context_slot_groups = []
            for i, (ctx_len, blocks) in enumerate(zip(context_lens, context_blocks)):
                num_slots = len(blocks) * self.attn_block_size
                valid = min(ctx_len, num_slots)
                context_slot_groups.append([i] * valid + [-1] * (num_slots - valid))
            context_slot_groups = align_and_pad(context_slot_groups, (target_bs, target_blocks * self.attn_block_size),
                                                itertools.repeat(-1))
        context_blocks = align_and_pad(context_blocks, (target_bs, target_blocks), itertools.repeat(-1))
        context_groups = align_and_pad(context_groups, (target_bs, target_blocks), itertools.repeat(-1))

        # TODO: cycle through dummy slots and blocks
        # dummy_slots = itertools.cycle(
        #    range(self._PAD_SLOT_ID, self._PAD_SLOT_ID + self.block_size))

        cur_offset = 0
        logits_indices = []
        logits_requests = []
        for req_id, qlen, log_pos in zip(req_ids, query_lens, contents.logits_positions):
            source = [cur_offset + x for x in log_pos]
            dest = [req_id] * len(log_pos)
            logits_indices.extend(source)
            logits_requests.extend(dest)
            if self.use_merged_prefill:
                cur_offset += qlen
            else:
                cur_offset += len(token_ids[0])

        attn_bias = None
        if self.use_merged_prefill:
            attn_bias = self._make_attn_bias(context_slot_groups, token_groups)
            attn_bias = attn_bias.to('hpu', non_blocking=True)
        else:
            attn_bias = None

        logits_indices = pad_list(logits_indices, round_up(len(logits_indices), self.logits_rounding),
                                  itertools.repeat(-1))

        if self.num_mamba_like_layers > 0:
            # COMPUTE query_start_loc (similar to GPU)
            # This is a cumulative sum of query lengths
            query_start_loc_p_cpu = torch.zeros(len(query_lens) + 1,
                                                dtype=torch.int32,
                                                device='cpu',
                                                pin_memory=self.pin_memory)
            query_start_loc_p_cpu[1:] = torch.cumsum(torch.tensor(query_lens, dtype=torch.int32), dim=0)

            num_computed_tokens_p_cpu = torch.zeros(len(contents.req_ids), dtype=torch.int32)
            # DP padding rows have no request: like the rows past len(req_ids) they get no initial state and the pad
            # state slots. They only come after the real rows (a dummy batch holds nothing else).
            mamba_req_ids = [req_id for req_id in contents.req_ids if req_id != DP_DUMMY_PREFILL_REQ_ID]
            assert mamba_req_ids == contents.req_ids[:len(mamba_req_ids)]

            for i, req_id in enumerate(mamba_req_ids):
                req_idx = self.input_batch.req_id_to_index[req_id]
                # Get num_computed_tokens for this specific request
                num_computed_tokens_p_cpu[i] = self.input_batch.num_computed_tokens_cpu[req_idx]

            has_initial_states_cpu = num_computed_tokens_p_cpu > 0
            # Pad to target_bs so that padding entries are properly
            # zeroed when used to mask initial_state in _extract_metadata.
            if len(has_initial_states_cpu) < target_bs:
                pad_his = torch.zeros(target_bs - len(has_initial_states_cpu), dtype=has_initial_states_cpu.dtype)
                has_initial_states_cpu = torch.cat([has_initial_states_cpu, pad_his])
            prep_initial_states = mamba_prep_initial_states(has_initial_states_cpu, self.mamba_split_prefill_graph)

            # The code below carefully constructs the chunks such that:
            # 1. Chunks contain tokens from a *single* sequence only.
            # 2. For every sequence, we are guaranteed that we can
            #    retrieve the mamba state *every* chunk_size tokens.
            # Constraint (1) dramatically simplifies the mamba2 kernels.
            # Constraint (2) dramatically simplifies the implementation
            # of prefix caching for mamba2 (wip). We need to take care
            # of the interaction with chunked prefill in order to
            # satisfy constraint (2).
            chunk_size = self.mamba_chunk_size
            assert chunk_size > 0
            nphysical_chunks = target_seq // chunk_size
            assert nphysical_chunks > 0, (f"target_seq={target_seq} must be >= chunk_size={chunk_size}")
            last_chunk_indices = [nphysical_chunks - 1 for _ in range(len(contents.req_ids))]

            mamba_block_size = self.cache_config.mamba_block_size
            (block_idx_last_computed_token_cpu,
             block_idx_first_scheduled_token_cpu,
             block_idx_last_scheduled_token_cpu) = \
                compute_prefix_caching_block_indices(
                    len(contents.req_ids),
                    context_lens,
                    query_lens,
                    mamba_block_size
                )

            req_indices = [self.input_batch.req_id_to_index[req_id] for req_id in mamba_req_ids]
            if self.use_prefix_caching:
                num_real = len(req_indices)
                load_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices,
                                                                       block_idx_last_computed_token_cpu[:num_real],
                                                                       target_bs)
                store_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices,
                                                                        block_idx_last_scheduled_token_cpu[:num_real],
                                                                        target_bs)
            else:
                zeros = [0] * len(req_indices)
                load_state_indices_cpu = store_state_indices_cpu = \
                    self.prepare_mamba_state_idxs(req_indices, zeros, target_bs)

            if self.use_prefix_caching:
                assert len(contents.req_ids) == 1
                assert mamba_block_size % self.mamba_chunk_size == 0
                # GDN never reads the chunk-to-block mapping built below, so it may
                # resume off the chunk grid, e.g. where the encoder cap stopped.
                if self._mamba_reads_chunk_grid and req_indices:
                    assert context_lens[0] % self.mamba_chunk_size == 0

                chunk_stride = mamba_block_size // self.mamba_chunk_size
                # Max mamba blocks to cache for this bucket (upper bound)
                max_cached_blocks = cdiv(target_seq, mamba_block_size) + 1

                # chunk_offset: scheduled-chunk index of the last chunk
                # of the first block to cache. Block boundaries fall at
                # absolute chunk (block+1)*chunk_stride-1; subtract the
                # first scheduled absolute chunk to get the local index.
                first_sched_chunk_abs = context_lens[0] // self.mamba_chunk_size
                first_block = block_idx_first_scheduled_token_cpu[0].item()
                chunk_offset = (first_block + 1) * chunk_stride - 1 - first_sched_chunk_abs

                all_blocks_caching_ranges_cpu = []
                all_mamba_chunks_to_block_mappings_cpu = []
                for group_idx in range(len(self.input_batch.block_table.block_tables)):
                    block_table_cpu_tensor = self.input_batch.block_table[group_idx].get_cpu_tensor()
                    first = block_idx_first_scheduled_token_cpu[0]
                    last = block_idx_last_scheduled_token_cpu[0]
                    if not req_indices:
                        # DP padding row: caches no blocks, so the ranges below stay all pad.
                        blocks_caching_range = block_table_cpu_tensor.new_empty(0)
                    else:
                        blocks_caching_range = block_table_cpu_tensor[req_indices[0], first:last + 1].clone()
                        if self._mamba_spec_decode and is_mamba_group(self.kv_cache_config.kv_cache_groups[group_idx]):
                            self._drop_stale_mamba_blocks(blocks_caching_range, group_idx, req_indices[0], int(first))
                    n_blocks = blocks_caching_range.shape[0]

                    # Compute scheduled-chunk index for each block's last chunk;
                    # clamp so partial last block maps to the last physical chunk.
                    chunk_indices = torch.arange(n_blocks, dtype=torch.int64) * chunk_stride + chunk_offset
                    chunk_indices = torch.clamp(chunk_indices, max=nphysical_chunks - 1)

                    mamba_chunks_to_block_mapping_cpu = torch.full((nphysical_chunks, ),
                                                                   self._MAMBA_PAD_BLOCK_ID,
                                                                   dtype=torch.int32,
                                                                   device='cpu')
                    mamba_chunks_to_block_mapping_cpu[chunk_indices] = blocks_caching_range

                    # Pad blocks_caching_range to fixed size for stable graph shapes
                    bcr_padded = torch.full((max_cached_blocks, ),
                                            self._MAMBA_PAD_BLOCK_ID,
                                            dtype=torch.int32,
                                            device='cpu')
                    bcr_padded[:n_blocks] = blocks_caching_range

                    all_blocks_caching_ranges_cpu.append(bcr_padded)
                    all_mamba_chunks_to_block_mappings_cpu.append(mamba_chunks_to_block_mapping_cpu)

                all_blocks_caching_ranges_cpu = torch.stack(all_blocks_caching_ranges_cpu, dim=0)
                all_mamba_chunks_to_block_mappings_cpu = torch.stack(all_mamba_chunks_to_block_mappings_cpu, dim=0)

                computed_tokens = context_lens[0]
                scheduled_tokens = query_lens[0]
                # Offsets index into seq_input = [init_state | scheduled_tokens],
                # so they must be relative to the scheduled portion, not absolute.
                offset = mamba_block_size - computed_tokens % mamba_block_size
                seqlens_offsets_for_blocks_cpu = []
                while offset < scheduled_tokens:
                    seqlens_offsets_for_blocks_cpu.append(offset)
                    offset += mamba_block_size
                seqlens_offsets_for_blocks_cpu.append(scheduled_tokens)
                # Pad to fixed size for stable graph shapes
                pad_val = seqlens_offsets_for_blocks_cpu[-1]
                while len(seqlens_offsets_for_blocks_cpu) < max_cached_blocks:
                    seqlens_offsets_for_blocks_cpu.append(pad_val)
                seqlens_offsets_for_blocks_cpu = torch.tensor(seqlens_offsets_for_blocks_cpu,
                                                              dtype=torch.int32,
                                                              device='cpu')

            # CREATE PADDING MASK HERE using target_bs and target_seq
            # Create mask on CPU: [target_bs, target_seq]
            padding_mask_cpu = torch.zeros(target_bs,
                                           target_seq,
                                           dtype=self.dtype,
                                           device='cpu',
                                           pin_memory=self.pin_memory)

            # Mark real tokens as True
            # query_lens has actual lengths (before padding)
            # contents.req_ids has actual number of requests (before padding)
            for i in range(len(contents.req_ids)):
                actual_len = query_lens[i]
                padding_mask_cpu[i, :actual_len] = 1.0

            # Flatten to [target_bs * target_seq, 1] for easy multiplication
            padding_mask_flat_cpu = padding_mask_cpu.view(-1, 1)

            load_indices_tensor = async_h2d_copy(load_state_indices_cpu, device=self.device)
            store_indices_tensor = async_h2d_copy(store_state_indices_cpu, device=self.device)

            has_initial_states_p = async_h2d_copy(has_initial_states_cpu, dtype=torch.int32)
            last_chunk_indices_p = async_h2d_copy(last_chunk_indices, dtype=torch.int32)

            padding_mask_flat = async_h2d_copy(padding_mask_flat_cpu, device=self.device)
            query_start_loc_p = async_h2d_copy(query_start_loc_p_cpu, dtype=torch.int32)

            if self.use_prefix_caching:
                blocks_caching_range = async_h2d_copy(all_blocks_caching_ranges_cpu, device=self.device)
                mamba_chunks_to_block_mapping = async_h2d_copy(all_mamba_chunks_to_block_mappings_cpu,
                                                               device=self.device)
                seqlens_offsets_for_blocks = async_h2d_copy(seqlens_offsets_for_blocks_cpu, device=self.device)
            else:
                blocks_caching_range = None
                mamba_chunks_to_block_mapping = None
                seqlens_offsets_for_blocks = None

        else:
            prep_initial_states = None
            load_indices_tensor = None
            store_indices_tensor = None
            has_initial_states_p = None
            last_chunk_indices_p = None
            padding_mask_flat = None
            query_start_loc_p = None
            blocks_caching_range = None
            seqlens_offsets_for_blocks = None
            mamba_chunks_to_block_mapping = None

        query_lens = async_h2d_copy(query_lens, dtype=torch.int32)
        token_ids = async_h2d_copy(token_ids, dtype=torch.int32)
        token_positions = async_h2d_copy(token_positions, dtype=torch.int32)
        token_slots = async_h2d_copy(token_slots, dtype=torch.int64)
        window_token_slots_t = None
        if window_token_slots is not None:
            window_token_slots_t = async_h2d_copy(window_token_slots, dtype=torch.int64)
        window_token_slots_by_group_t = None
        if window_token_slots_by_group is not None:
            window_token_slots_by_group_t = torch.tensor(window_token_slots_by_group,
                                                         dtype=torch.int64,
                                                         device=self.device)
        logits_indices = async_h2d_copy(logits_indices, dtype=torch.int32)
        context_lens = async_h2d_copy(context_lens, dtype=torch.int32)
        context_blocks_t: Optional[torch.tensor]
        context_blocks_t = async_h2d_copy(context_blocks, dtype=torch.int32).flatten() if target_blocks > 0 else None
        window_context_blocks_t = None
        window_context_blocks_by_group_t = None
        # Only keep the last window_size // block_size context blocks per sequence.
        # window_context_blocks_raw was sliced from the UNPADDED per-request block
        # lists (before align_and_pad appended -1 sentinels), so it holds each
        # request's real last-window blocks. Pad it to (target_bs, sliding_block_size)
        # -- a fixed-width bucket independent of target_blocks -- rather than reusing
        # context_blocks' batch-wide target_blocks shape.
        if self.interleaved_sliding_window and self._get_model_type() == "gemma4" and target_blocks > 0:
            window_context_blocks = align_and_pad(window_context_blocks_raw, (target_bs, sliding_block_size),
                                                  itertools.repeat(-1))
            window_context_blocks_t = async_h2d_copy(window_context_blocks, dtype=torch.int32).flatten()
            if window_context_blocks_raw_by_group is not None:
                # Per-group window frames, stacked on dim 0 and flattened to
                # each group's [target_bs * frame] row (the frame width and
                # every derived mask stay the shared ones).
                window_context_blocks_by_group_t = torch.tensor([
                    align_and_pad(raws_g, (target_bs, sliding_block_size), itertools.repeat(-1))
                    for raws_g in window_context_blocks_raw_by_group
                ],
                                                                dtype=torch.int32,
                                                                device=self.device).flatten(1)

        image_seg_ids_t = None
        if self._gemma4_mm_prefix:
            image_seg_ids_t = self._build_image_seg_ids(req_ids, target_bs, target_seq)

        attn_metadata = HPUAttentionMetadataV1.make_prefill_metadata(
            seq_lens_tensor=query_lens,
            context_lens_tensor=context_lens,
            slot_mapping=token_slots,
            block_list=context_blocks_t,
            attn_bias=attn_bias,
            block_size=self.attn_block_size,
            prep_initial_states=prep_initial_states,
            has_initial_states_p=has_initial_states_p,
            last_chunk_indices_p=last_chunk_indices_p,
            load_indices_tensor=load_indices_tensor,
            store_indices_tensor=store_indices_tensor,
            query_start_loc=query_start_loc_p,
            padding_mask_flat=padding_mask_flat,
            blocks_caching_range=blocks_caching_range,
            mamba_chunks_to_block_mapping=mamba_chunks_to_block_mapping,
            seqlens_offsets_for_blocks=seqlens_offsets_for_blocks,
            window_block_list=window_context_blocks_t,
            window_slot_mapping=window_token_slots_t,
            window_slot_mapping_by_group=window_token_slots_by_group_t,
            window_block_list_by_group=window_context_blocks_by_group_t,
            image_seg_ids=image_seg_ids_t)
        return PrefillInputData(request_ids=[req_ids],
                                prompt_lens=[query_lens],
                                token_ids=[token_ids],
                                position_ids=[token_positions],
                                attn_metadata=[attn_metadata],
                                logits_indices=[logits_indices],
                                logits_requests=[logits_requests])

    def _create_dummy_prefill_batch_contents(self, num_prefills: int) -> list[PrefillInputData]:
        req_id = DP_DUMMY_PREFILL_REQ_ID
        context_len = 127 if has_kv_transfer_group() else 0
        query_len = 1 if has_kv_transfer_group() else 128
        prompt_tokens = 128
        token_ids = list(int(i) for i in range(query_len))
        num_blocks = round_up(context_len + query_len, self.attn_block_size) // self.attn_block_size
        blocks = [0] * num_blocks
        num_output_logits = context_len + query_len - prompt_tokens + 1
        logits_positions = list(range(query_len - num_output_logits, query_len))

        new_batch_contents = BatchContents(
            req_ids=[req_id],
            token_ids=[token_ids],
            context_lens=[context_len],
            blocks=[blocks],
            sliding_blocks=[
                blocks[-(self.sliding_window // self.attn_block_size + 1):]
                if self._get_sliding_window_group_id() is not None else []
            ],
            sliding_blocks_by_group=([[blocks[-(self.sliding_window // self.attn_block_size + 1):]] *
                                      len(self._get_sliding_window_group_ids())]
                                     if len(self._get_sliding_window_group_ids()) > 1 else []),
            logits_positions=[logits_positions],
        )

        outputs = [self._form_prefill_batch(new_batch_contents.clone()) for _ in range(num_prefills)]
        return outputs

    def _prepare_prefill_inputs(self, num_prefills, num_decodes,
                                num_scheduled_tokens: list[int]) -> tuple[PrefillInputData, Optional[PrefillInputData]]:
        all_batch_contents, num_pad_across_dp = \
            self._extract_prefill_batch_contents(
                num_prefills, num_decodes, num_scheduled_tokens)
        all_batches = [self._form_prefill_batch(bc) for bc in all_batch_contents]
        merge_contents(all_batches[0], *all_batches[1:])

        dummy_prefill_input_batches = None
        if num_pad_across_dp > 0:
            dummy_prefill_input_batches = \
                self._create_dummy_prefill_batch_contents(num_pad_across_dp)
            merge_contents(dummy_prefill_input_batches[0], *dummy_prefill_input_batches[1:])
        return all_batches[0], dummy_prefill_input_batches[0] if dummy_prefill_input_batches else None

    def _create_decode_input_data(self,
                                  num_decodes,
                                  num_scheduled_tokens,
                                  context_lens,
                                  block_table_cpu_tensor,
                                  scheduler_output=None,
                                  dp_dummy=False,
                                  sliding_block_table_cpu=None,
                                  sliding_block_tables_by_group=None) -> DecodeInputData:

        decode_block_size = self.attn_block_size

        # NOTE(kzawora): the +1 is what causes this entire thing to work,
        # as in the paged attention, we don't fetch just the context from cache,
        # but also kvs for the current token
        num_blocks = np.ceil((context_lens + 1) / decode_block_size).astype(np.int32).tolist()

        num_tokens_per_req = num_scheduled_tokens[:num_decodes]
        num_tokens = max(num_tokens_per_req)
        # Spec decode to use seed buckets to get padded batch size. Mamba2
        # hybrids do so also for steps without drafts: their decode graphs
        # depend on the per-request batch, which warmup covers for seed buckets.
        seek_buckets = bool(num_tokens > 1) or self._mamba_spec_decode

        # PAD FOR STATIC SHAPES.
        padded_batch_size: int
        padded_batch_size = self.bucketing_manager.find_decode_bucket(num_decodes, sum(num_blocks), seek_buckets)[0]

        # dp aware padding
        padded_batch_size += self.get_dp_padding(padded_batch_size)

        total_num_scheduled_tokens = sum(num_tokens_per_req)
        num_tokens_per_req = num_tokens_per_req + [0] * (padded_batch_size - num_decodes)

        block_tables_list = []
        for i, n in enumerate(num_blocks):
            seq_block_table = block_table_cpu_tensor[i, :n].tolist()
            assert len(seq_block_table) == n
            if num_tokens == 1:
                block_tables_list.append(seq_block_table)
                continue
            # Spec decode: row j is the token at position context_lens[i] + j
            # and must attend up to and including itself, which can already be
            # in the next block. Padded rows (beyond the request's own tokens)
            # write to dummy slots below and only need a single block.
            for j in range(num_tokens):
                if j < num_tokens_per_req[i]:
                    n_j = (int(context_lens[i]) + j) // decode_block_size + 1
                    block_tables_list.append(seq_block_table if n_j == n else block_table_cpu_tensor[i, :n_j].tolist())
                else:
                    block_tables_list.append(seq_block_table[:1])
        # Retained window rows of the sliding group's own table, in gather
        # order (columns 0..L-1; freed blocks pop from the front). The cap
        # bounds the tolist(); the tail slice below fixes the frame width.
        sliding_block_tables_full: list[list[int]] = []
        if sliding_block_table_cpu is not None:
            sw_row_caps = (self.sliding_window // decode_block_size + 2 +
                           round_up(num_tokens, decode_block_size) // decode_block_size)
            for i in range(num_decodes):
                sw_row_cap = min(sw_row_caps, sliding_block_table_cpu.shape[1])
                seq_sw = _trim_trailing_null_blocks(sliding_block_table_cpu[i, :sw_row_cap].tolist())
                if not seq_sw:
                    # DP dummy / warmup row: keep the window bucket width.
                    seq_sw = [0] * (self.sliding_window // decode_block_size + 1)
                sliding_block_tables_full.append(seq_sw)
        # The same retained rows of every sliding group (multi-group window
        # storage): structurally identical frames, each group's own ids.
        sliding_block_rows_by_group: list[list[list[int]]] = []
        window_block_list_by_group = None
        if sliding_block_tables_by_group is not None:
            sw_row_caps = (self.sliding_window // decode_block_size + 2 +
                           round_up(num_tokens, decode_block_size) // decode_block_size)
            for tbl in sliding_block_tables_by_group:
                per_group = []
                for i in range(num_decodes):
                    cap = min(sw_row_caps, tbl.shape[1])
                    seq_sw = _trim_trailing_null_blocks(tbl[i, :cap].tolist())
                    if not seq_sw:
                        seq_sw = [0] * (self.sliding_window // decode_block_size + 1)
                    per_group.append(seq_sw)
                sliding_block_rows_by_group.append(per_group)

        ###################################
        # initialize positions with padding
        # POSITIONS. [batch, num_tokens]
        # NOTE(Chendi): Follow GPU_Model_Runner to use global
        # self.positions_cpu, which updated in prepare_inputs from
        # self.input_batch.num_computed_tokens_cpu[req_indices]
        positions = torch.zeros((padded_batch_size, num_tokens), dtype=torch.int32)
        if num_tokens == 1:
            positions[:num_decodes] = self.positions_cpu[:num_decodes].view(-1, 1)
        else:
            # per request using universal self.positions_cpu then pad
            position_split_tensors = torch.split(self.positions_cpu[:total_num_scheduled_tokens], num_tokens_per_req)
            positions[:num_decodes] = \
                pad_sequence(list(position_split_tensors),
                                batch_first=True,
                                padding_value=0)[:num_decodes]

        padded_index = torch.zeros((padded_batch_size, num_tokens), dtype=torch.int64)
        index = positions.to(torch.int64)[:num_decodes]
        padded_index[:num_decodes] = index

        input_mrope_positions_list: list[list[int]] = [[] for _ in range(3)]
        if self.uses_mrope:
            for idx, req_id in enumerate(self.input_batch.req_ids[:num_decodes]):
                seq_data = self.requests[req_id]
                context_len = context_lens[idx]
                position = context_len
                if seq_data.mrope_position_delta is not None:
                    seq_data.mrope_position_delta = int(seq_data.mrope_position_delta)
                    pos_for_mrope = MRotaryEmbedding \
                        .get_next_input_positions(
                            seq_data.mrope_position_delta,
                            context_len=context_len,
                            seq_len=context_len + 1)
                else:
                    pos_for_mrope = [[position]] * 3
                for idx in range(3):
                    input_mrope_positions_list[idx].extend(pos_for_mrope[idx])

            positions = torch.tensor(input_mrope_positions_list, dtype=torch.int32, device='cpu')

            # Pad the right side of input_mrope_positions by padded_batch_size
            pad_size = padded_batch_size - positions.size(1)
            if pad_size > 0:
                positions = F.pad(positions, (0, pad_size), value=-1, mode='constant')

        ###################################
        # initialize token_ids with padding
        # TOKEN_IDS. [batch, num_tokens]
        # NOTE(Chendi): Follow GPU_Model_Runner to use global
        # self.input_ids_cpu, which updated in prepare_inputs from
        # self.input_batch.token_ids_cpu[:total_num_scheduled_tokens]
        token_ids = torch.zeros((padded_batch_size, num_tokens), dtype=torch.int32)
        if num_tokens == 1:
            token_ids[:num_decodes] = self.input_ids_cpu[:num_decodes].view(-1, 1)
        else:
            token_ids_split_tensors = torch.split(self.input_ids_cpu[:total_num_scheduled_tokens], num_tokens_per_req)
            token_ids[:num_decodes] = \
                pad_sequence(list(token_ids_split_tensors),
                                batch_first=True,
                                padding_value=0)[:num_decodes]

        ###################################
        # SLOT_MAPPING [batch, 1]
        # The "slot" is the "physical index" of a token in the KV cache.
        # Look up the block_idx in the block table (logical<>physical map)
        # to compute this.
        block_number = torch.ones((padded_batch_size, num_tokens), dtype=torch.int32) * self._PAD_BLOCK_ID
        block_number[:num_decodes] = torch.gather(input=block_table_cpu_tensor,
                                                  dim=1,
                                                  index=(index // decode_block_size))
        block_number.apply_(self._resolve_block)

        block_offsets = padded_index % decode_block_size
        slot_mapping = block_number * decode_block_size + block_offsets
        # set an out of range value for the padding tokens so that they
        # are ignored when inserting into the KV cache.
        slot_mapping = slot_mapping[:padded_batch_size]
        # decode_block_size is attn_block_size, so the pad row (kernel-block units, see attn_pad_ids) is exactly
        # decode_block_size slots starting at _PAD_SLOT_ID: cycling over it keeps padding tokens in the pad row.
        dummy_slots = pad_slot_cycle(self._PAD_SLOT_ID, decode_block_size)
        slot_mapping[num_decodes:].apply_(lambda _, ds=dummy_slots: next(ds))
        if num_tokens > 1:
            # Padded tokens of requests with fewer drafts than the others got
            # position 0 from pad_sequence; writing their KV there would clobber
            # the request's first token. Send them to dummy slots as well.
            pad_tokens = torch.arange(num_tokens)[None, :] >= torch.tensor(num_tokens_per_req[:num_decodes])[:, None]
            num_pad_tokens = int(pad_tokens.sum())
            if num_pad_tokens:
                slot_mapping[:num_decodes][pad_tokens] = torch.tensor(
                    [next(dummy_slots) for _ in range(num_pad_tokens)], dtype=slot_mapping.dtype)
        window_slot_mapping = None
        if sliding_block_tables_full:
            # Sliding layers write their KV through the sliding group's own
            # window-sized rows; pad and draft-pad entries keep the base
            # slot_mapping's dummy-slot values.
            window_slot_mapping = slot_mapping.clone()
            for i in range(num_decodes):
                rows = [self._resolve_block(b) for b in sliding_block_tables_full[i]]
                n_tok = min(num_tokens_per_req[i], num_tokens)
                chunk_end = int(context_lens[i]) + n_tok
                pos_list = list(range(int(context_lens[i]), chunk_end))
                for j, slot in enumerate(sliding_window_slot_ids(rows, pos_list, decode_block_size, chunk_end)):
                    window_slot_mapping[i, j] = slot
        window_slot_mapping_by_group = None
        if sliding_block_rows_by_group:
            # Multiple sliding groups: each group's decode slots come from its
            # own window rows; pad/draft-pad entries keep the dummy slots.
            window_slot_mapping_by_group = [slot_mapping.clone() for _ in sliding_block_rows_by_group]
            for g, tables_g in enumerate(sliding_block_rows_by_group):
                for i in range(num_decodes):
                    rows = [self._resolve_block(b) for b in tables_g[i]]
                    n_tok = min(num_tokens_per_req[i], num_tokens)
                    chunk_end = int(context_lens[i]) + n_tok
                    pos_list = list(range(int(context_lens[i]), chunk_end))
                    for j, slot in enumerate(sliding_window_slot_ids(rows, pos_list, decode_block_size, chunk_end)):
                        window_slot_mapping_by_group[g][i, j] = slot

        # Async scheduling with speculative decoding: the positions above count
        # all drafts of the previous step as accepted, while delta of them (per
        # request, on the device, see _async_spec_shift) were rejected. The
        # device moves every token back by its delta: positions and block usage
        # arithmetically, slots by picking the variant built here for it.
        async_spec_shift = self._async_spec_shift_active(scheduler_output)
        # This step's delta, for _copy_mamba_spec_boundary_states_async (None: exact counts).
        self._async_spec_delta = None
        if async_spec_shift:
            if self.uses_mrope or self.interleaved_sliding_window or self.model_has_chunked_attention:
                raise NotImplementedError("Async speculative decoding supports neither M-RoPE, sliding window "
                                          "nor chunked attention.")
            delta, num_valid_prev, resume_valid_prev = self._async_spec_shift(self.input_batch.req_ids[:num_decodes],
                                                                              padded_batch_size)
            self._async_spec_delta = delta
            delta_rows = delta.view(-1, 1).expand(-1, num_tokens).reshape(-1)
            real_tokens = torch.zeros((padded_batch_size, num_tokens), dtype=torch.bool)
            real_tokens[:num_decodes] = (torch.arange(num_tokens)[None, :]
                                         < torch.tensor(num_tokens_per_req[:num_decodes])[:, None])
            slot_variants = [slot_mapping] + [
                self._shifted_slot_mapping(slot_mapping, padded_index, real_tokens, block_table_cpu_tensor, num_decodes,
                                           shift, decode_block_size)
                for shift in range(1, self.speculative_config.num_speculative_tokens + 1)
            ]

        #####################################
        # NOTE(Chendi): Since we can't actually do num_tokens = 2,
        # convert to [batch_size * num_tokens, 1]
        if num_tokens > 1:
            token_ids = token_ids.view(-1, 1)
            positions = padded_index.view(-1, 1)
            slot_mapping = slot_mapping.view(-1, 1)
            if window_slot_mapping is not None:
                window_slot_mapping = window_slot_mapping.view(-1, 1)

        logits_indices = torch.zeros(padded_batch_size, dtype=torch.int32, device='cpu')

        # NOTE(Chendi): num_tokens might be > 1 in spec decode case,
        # example:
        # num_scheduled_tokens = [2, 1, 2, 1]
        # padded tokens_id = \
        #     [[tok_0, tok_1], [tok_2, pad], [tok_4, tok_4], [tok_6, pad]]
        # num_tokens = 2
        # query_start_loc_list = [2, 3, 6, 7]
        # query_start_loc_cpu = [0, 2, 3, 6, 7]
        # logits_indices = [1, 2, 5, 6] => the last token of each request
        query_start_loc_list = [i * num_tokens + n for i, n in enumerate(num_scheduled_tokens[:num_decodes])]
        query_start_loc_cpu = torch.empty((padded_batch_size + 1, ),
                                          dtype=torch.int32,
                                          device="cpu",
                                          pin_memory=self.pin_memory)
        query_start_loc_np = query_start_loc_cpu.numpy()
        query_start_loc_np[0] = 0
        query_start_loc_np[1:num_decodes + 1] = np.array(query_start_loc_list)

        logits_indices[:num_decodes] = query_start_loc_cpu[1:num_decodes + 1] - 1

        positions_device = async_h2d_copy(positions, device=self.device)
        if async_spec_shift:
            # The padded rows of a request are at position 0 (pad_sequence above),
            # so its delta would move them below 0, out of the RoPE table.
            positions_device = (positions_device - delta_rows.view(-1, 1).to(positions_device.dtype)).clamp(min=0)
        block_tables_list = self._resolve_all_blocks(block_tables_list)
        if sliding_block_tables_full:
            sliding_block_tables_full = self._resolve_all_blocks(sliding_block_tables_full)

        # CONTEXT_LENS [batch_size]
        block_list, block_groups, block_usage, *block_ends = \
            self.get_habana_paged_attn_buffers(
                block_tables_list,
                slot_mapping.tolist(),
                padded_batch_size * num_tokens,
                block_size=decode_block_size,
                with_block_ends=async_spec_shift,
            )

        indexer_block_index = None
        if self.dsa_index_topk is not None and num_tokens == 1:
            index_width = self._dsa_index_width(padded_batch_size, block_list.shape[0],
                                                max((len(bt) for bt in block_tables_list), default=0),
                                                decode_block_size)
            if index_width is not None:
                indexer_block_index = self._build_dsa_block_index(block_tables_list, padded_batch_size,
                                                                  block_list.shape[0], index_width)

        if self.interleaved_sliding_window:
            sliding_block_size = (self.sliding_window // decode_block_size)

            # Adjust sliding block size for specific model types
            model_type = self._get_model_type()
            if model_type is not None and model_type in ["gpt_oss"]:
                sliding_block_size += 1

            if sliding_block_tables_full:
                # Window-sized storage: the window reads gather the sliding
                # group's own (window-sized) rows; keep the last
                # sliding_block_size rows so the frame width matches warmup.
                window_block_tables = [bt[-sliding_block_size:] for bt in sliding_block_tables_full]
            else:
                window_block_tables = [block_table[-sliding_block_size:] for block_table in block_tables_list]
            # Sliding window blocks have scattered IDs (not identity layout),
            # so force non-contiguous mode to use gather-by-id fetch
            window_slot_src = window_slot_mapping if window_slot_mapping is not None else slot_mapping
            window_block_list, window_block_groups, window_block_usage = \
                self.get_habana_paged_attn_buffers(
                    window_block_tables, window_slot_src.tolist(),
                    padded_batch_size * num_tokens,
                    block_size=decode_block_size,
                    force_non_contiguous=True)
            # Multiple sliding groups: only the block ids differ per group --
            # groups/usage/mapping/bias derive from per-request structure that
            # is identical across the sliding groups, so they stay shared.
            window_block_list_by_group = None
            if sliding_block_rows_by_group:
                window_block_lists_by_group = []
                for tables_g in sliding_block_rows_by_group:
                    window_block_tables_g = [bt[-sliding_block_size:] for bt in tables_g]
                    wbl_g, _, _ = self.get_habana_paged_attn_buffers(window_block_tables_g,
                                                                     window_slot_src.tolist(),
                                                                     padded_batch_size * num_tokens,
                                                                     block_size=decode_block_size,
                                                                     force_non_contiguous=True)
                    assert len(wbl_g) == len(window_block_list), (
                        "sliding groups drifted apart: per-group window row counts must match "
                        f"({len(wbl_g)} vs {len(window_block_list)})")
                    window_block_lists_by_group.append(wbl_g)
                window_block_list_by_group = torch.stack(window_block_lists_by_group).to(dtype=torch.int32)

        if self.model_has_chunked_attention:
            chunk_size_in_blocks = (self.model.model.config.text_config.attention_chunk_size // decode_block_size)
            seq_lens_block = [len(block_table) for block_table in block_tables_list]
            num_seq_chunks = [math.ceil(sl / chunk_size_in_blocks) - 1 for sl in seq_lens_block]
            block_tables_chunk = [
                block_table[num_seq_chunks[i] * chunk_size_in_blocks:]
                for i, block_table in enumerate(block_tables_list)
            ]
            chunked_block_list, chunked_block_groups, chunked_block_usage = \
                self.get_habana_paged_attn_buffers(
                    block_tables_chunk, slot_mapping.tolist(),
                    padded_batch_size * num_tokens,
                    block_size=decode_block_size)

        if self.num_mamba_like_layers > 0:
            mamba_block_size = self.cache_config.mamba_block_size
            (block_idx_last_computed_token_cpu,
             block_idx_first_scheduled_token_cpu,
             block_idx_last_scheduled_token_cpu) = \
                compute_prefix_caching_block_indices(
                    num_decodes,
                    context_lens,
                    num_scheduled_tokens,
                    mamba_block_size
                )

            # A DP dummy decode has no request: input batch row 0 is a real one, so it takes the pad state slots.
            req_indices = [] if dp_dummy else list(range(num_decodes))
            spec_window_cols = None
            if self._mamba_spec_decode and self.use_prefix_caching and scheduler_output is not None:
                # The conv window is read from the first slot of the previous
                # step and written to the first slot of this one.
                spec_window_cols = self._mamba_spec_window_cols(req_indices, context_lens, num_scheduled_tokens)
                load_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices, spec_window_cols[0],
                                                                       padded_batch_size, self._mamba_spec_group_ids)
                store_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices, spec_window_cols[1],
                                                                        padded_batch_size, self._mamba_spec_group_ids)
            elif self.use_prefix_caching:
                num_real = len(req_indices)
                load_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices,
                                                                       block_idx_last_computed_token_cpu[:num_real],
                                                                       padded_batch_size)
                store_state_indices_cpu = self.prepare_mamba_state_idxs(req_indices,
                                                                        block_idx_last_scheduled_token_cpu[:num_real],
                                                                        padded_batch_size)
            else:
                zeros = [0] * len(req_indices)
                load_state_indices_cpu = store_state_indices_cpu = \
                    self.prepare_mamba_state_idxs(req_indices, zeros, padded_batch_size)

            if self._mamba_spec_decode and num_tokens > 1:
                # Attention infers the batch of flattened queries from
                # seq_lens_tensor, and with spec decode every token is its own
                # decode row (1 for a real token, 0 for padding).
                seq_lens_cpu = (torch.arange(num_tokens)[None, :]
                                < torch.tensor(num_tokens_per_req)[:, None]).to(torch.int32).flatten()
                if self.pin_memory:
                    seq_lens_cpu = seq_lens_cpu.pin_memory()
            else:
                seq_lens_cpu = torch.tensor(num_tokens_per_req,
                                            dtype=torch.int32,
                                            device='cpu',
                                            pin_memory=self.pin_memory)

            query_start_loc_p_cpu = torch.zeros(len(seq_lens_cpu) + 1,
                                                dtype=torch.int32,
                                                device='cpu',
                                                pin_memory=self.pin_memory)
            query_start_loc_p_cpu[1:] = torch.cumsum(seq_lens_cpu.clone().to(dtype=torch.int32), dim=0)

            seq_lens_tensor = async_h2d_copy(seq_lens_cpu, device=self.device)
            load_indices_tensor = async_h2d_copy(load_state_indices_cpu, device=self.device)
            store_indices_tensor = async_h2d_copy(store_state_indices_cpu, device=self.device)
            query_start_loc_p = async_h2d_copy(query_start_loc_p_cpu, dtype=torch.int32)

            mamba_spec_load_indices = mamba_spec_store_indices = mamba_spec_conv_offsets = None
            if self._mamba_spec_decode:
                spec_load_cpu, spec_store_cpu, spec_conv_offsets_cpu = \
                    self._prepare_mamba_spec_decode_idxs(req_indices, padded_batch_size, num_tokens, spec_window_cols)
                mamba_spec_load_indices = async_h2d_copy(spec_load_cpu, device=self.device)
                mamba_spec_store_indices = async_h2d_copy(spec_store_cpu, device=self.device)
                mamba_spec_conv_offsets = async_h2d_copy(spec_conv_offsets_cpu, device=self.device)
                if async_spec_shift:
                    mamba_spec_load_indices, mamba_spec_conv_offsets = self._async_mamba_spec_load_idxs(
                        req_indices, padded_batch_size, resume_valid_prev,
                        spec_window_cols[0] if spec_window_cols is not None else None)

        else:
            seq_lens_tensor = None
            load_indices_tensor = None
            store_indices_tensor = None
            query_start_loc_p = None
            mamba_spec_load_indices = mamba_spec_store_indices = mamba_spec_conv_offsets = None

        # CPU<>HPU sync *should not* happen here.
        block_list_device = async_h2d_copy(block_list, device=self.device)
        block_usage_device = async_h2d_copy(block_usage, device=self.device)
        block_groups_device = async_h2d_copy(block_groups, device=self.device)
        slot_mapping_device = async_h2d_copy(slot_mapping, device=self.device)
        if async_spec_shift:
            block_usage_device, block_groups_device = self._shift_paged_attn_buffers(
                block_usage_device, block_groups_device, async_h2d_copy(block_ends[0], device=self.device), delta_rows,
                decode_block_size)
            # Gaudi has no int64 gather; slots fit in int32.
            slot_variants_cpu = torch.stack(slot_variants)
            assert int(slot_variants_cpu.max()) < 2**31
            slot_variants_device = async_h2d_copy(slot_variants_cpu.to(torch.int32), device=self.device)
            slot_mapping_device = slot_variants_device.view(len(slot_variants), -1).gather(
                0,
                delta_rows.to(torch.long).view(1, -1)).view(slot_mapping_device.shape).to(slot_mapping_device.dtype)
        window_slot_mapping_device = (async_h2d_copy(window_slot_mapping, device=self.device) if
                                      (self.interleaved_sliding_window and window_slot_mapping is not None) else None)
        window_slot_mapping_by_group_device = (torch.stack(window_slot_mapping_by_group).to(
            device=self.device, dtype=torch.int32) if window_slot_mapping_by_group is not None else None)
        window_block_list_by_group_device = (async_h2d_copy(window_block_list_by_group, device=self.device)
                                             if window_block_list_by_group is not None else None)
        window_block_list_device = async_h2d_copy(window_block_list,
                                                  device=self.device) if self.interleaved_sliding_window else None
        window_block_usage_device = async_h2d_copy(window_block_usage,
                                                   device=self.device) if self.interleaved_sliding_window else None
        window_block_groups_device = async_h2d_copy(window_block_groups,
                                                    device=self.device) if self.interleaved_sliding_window else None
        chunked_block_list_device = async_h2d_copy(chunked_block_list,
                                                   device=self.device) if self.model_has_chunked_attention else None
        chunked_block_usage_device = async_h2d_copy(chunked_block_usage,
                                                    device=self.device) if self.model_has_chunked_attention else None
        chunked_block_groups_device = async_h2d_copy(chunked_block_groups,
                                                     device=self.device) if self.model_has_chunked_attention else None

        token_ids_device = async_h2d_copy(token_ids, device=self.device)
        # when DP also enabled, some DP ranks will exeucte dummy run with empty
        # SchedulerOutput, in this case we need skip the prepare_input_ids
        if self.use_async_spec_decode and scheduler_output is not None:
            if num_tokens > 1:
                token_ids_device = token_ids_device.view(-1, 1)
            self._scatter_async_spec_input_ids(token_ids_device, self.input_batch.req_ids[:num_decodes], num_tokens,
                                               num_tokens_per_req)
        elif self.use_async_scheduling and scheduler_output is not None:
            # _prepare_input_ids only writes the rows of requests that were in
            # the previous step, so seed the decode rows with the host-side
            # input ids first. Otherwise a decode request that was not in the
            # previous step reads a stale token from input_ids_hpu.
            if num_tokens == 1:
                self.input_ids_hpu[:num_decodes].copy_(token_ids_device[:num_decodes].view(-1))
            else:
                self.input_ids_hpu[:total_num_scheduled_tokens].copy_(
                    async_h2d_copy(self.input_ids_cpu[:total_num_scheduled_tokens], device=self.device))
            self._prepare_input_ids(scheduler_output)
            if num_tokens == 1:
                token_ids_device[:num_decodes] = self.input_ids_hpu[:num_decodes].view(-1, 1)
            else:
                token_ids_split_tensors = torch.split(self.input_ids_hpu[:total_num_scheduled_tokens],
                                                      num_tokens_per_req[:num_decodes])
                # token_ids was already reshaped to [padded_batch*num_tokens, 1]
                # (via view(-1,1) in the CPU prepare path above) before the
                # async_h2d_copy, so token_ids_device has the same flat shape.
                # Index [:num_decodes*num_tokens] to write all rows for the
                # decode region (not just the first num_decodes rows).
                token_ids_device[:num_decodes * num_tokens] = \
                    pad_sequence(list(token_ids_split_tensors),
                                    batch_first=True,
                                    padding_value=0)[:num_decodes].view(-1, 1)

            #####################################
            # NOTE(Chendi): Since we can't actually do num_tokens = 2,
            # convert to [batch_size * num_tokens, 1]
            if num_tokens > 1:
                token_ids_device = token_ids_device.view(-1, 1)

        # call prepare_spec_decode_inputs to get the logits indices and
        if scheduler_output is not None:
            logits_indices, spec_decode_metadata = self._prepare_spec_decode_inputs(scheduler_output, logits_indices,
                                                                                    token_ids_device, num_tokens)
        else:
            spec_decode_metadata = None
        logits_indices_device = async_h2d_copy(logits_indices, device=self.device)

        attn_metadata = HPUAttentionMetadataV1.make_decode_metadata(
            block_list=block_list_device,
            block_usage=block_usage_device,
            block_groups=block_groups_device,
            input_positions=None,
            slot_mapping=slot_mapping_device,
            block_size=decode_block_size,
            window_block_list=window_block_list_device,
            window_slot_mapping_by_group=window_slot_mapping_by_group_device,
            window_block_list_by_group=window_block_list_by_group_device,
            window_block_usage=window_block_usage_device,
            window_block_groups=window_block_groups_device,
            window_slot_mapping=window_slot_mapping_device,
            chunked_block_list=chunked_block_list_device,
            chunked_block_usage=chunked_block_usage_device,
            chunked_block_groups=chunked_block_groups_device,
            load_indices_tensor=load_indices_tensor,
            store_indices_tensor=store_indices_tensor,
            seq_lens_tensor=seq_lens_tensor,
            query_start_loc=query_start_loc_p,
            indexer_block_index=async_h2d_copy(indexer_block_index, device=self.device)
            if indexer_block_index is not None else None,
            mamba_spec_load_indices=mamba_spec_load_indices,
            mamba_spec_store_indices=mamba_spec_store_indices,
            mamba_spec_conv_offsets=mamba_spec_conv_offsets,
        )

        return DecodeInputData(num_decodes=num_decodes,
                               token_ids=token_ids_device,
                               position_ids=positions_device,
                               logits_indices=logits_indices_device,
                               attn_metadata=attn_metadata,
                               spec_decode_metadata=spec_decode_metadata)

    def _prepare_decode_inputs(self,
                               num_decodes,
                               num_scheduled_tokens,
                               scheduler_output=None) -> tuple[DecodeInputData, Optional[DecodeInputData]]:
        # Decodes run as one single padded batch with shape [batch, 1]
        #
        # We need to set _PAD_SLOT_ID for the padding tokens in the
        # slot_mapping, such that the attention KV cache insertion
        # logic knows to ignore those indicies. Otherwise, the
        # padding data can be dummy since we have a causal mask.

        num_pad_across_dp = self.get_dp_padding(num_decodes)
        if num_decodes == 0:
            if num_pad_across_dp > 0:
                dummy_decode_input_data = self._create_dummy_decode_input_data()
                return DecodeInputData(num_decodes=0), dummy_decode_input_data
            return DecodeInputData(num_decodes=0), None
        sliding_gid = self._get_sliding_window_group_id()
        sliding_group_ids = self._get_sliding_window_group_ids()
        return self._create_decode_input_data(
            num_decodes,
            num_scheduled_tokens,
            self.input_batch.num_computed_tokens_cpu[:num_decodes],
            self.input_batch.block_table[self._get_attention_group_id_for_hybrid()].get_cpu_tensor(),
            scheduler_output,
            sliding_block_table_cpu=(self.input_batch.block_table[sliding_gid].get_cpu_tensor()
                                     if sliding_gid is not None else None),
            sliding_block_tables_by_group=(
                [self.input_batch.block_table[gid].get_cpu_tensor()
                 for gid in sliding_group_ids] if len(sliding_group_ids) > 1 else None)), None

    def _create_dummy_decode_input_data(self) -> DecodeInputData:
        # create dummy decode input data with batch size 1
        num_dummy_decodes = 1
        num_dummy_scheduled_tokens = [1]
        context_lens = np.array([128])
        block_table_cpu_tensor = torch.zeros([self._dummy_num_blocks], dtype=torch.int32).reshape(1, -1)
        sliding_table_cpu = None
        if self._get_sliding_window_group_id() is not None:
            # Same window-row shapes a real decode gathers, so the DP dummy
            # keeps the warmed-up window bucket shapes.
            sw_rows = self.sliding_window // self.attn_block_size + 1
            sliding_table_cpu = torch.zeros([max(sw_rows, 1)], dtype=torch.int32).reshape(1, -1)
        return self._create_decode_input_data(num_dummy_decodes,
                                              num_dummy_scheduled_tokens,
                                              context_lens,
                                              block_table_cpu_tensor,
                                              dp_dummy=True,
                                              sliding_block_table_cpu=sliding_table_cpu)

    def _get_cumsum_and_arange(
        self,
        num_tokens: np.ndarray,
        cumsum_dtype: Optional[np.dtype] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get the cumulative sum and batched arange of the given array.
        # E.g., [2, 5, 3] -> ([2, 7, 10], [0, 1, 0, 1, 2, 3, 4, 0, 1, 2])
        # Equivalent to but faster than:
        # np.concatenate([np.arange(n) for n in num_tokens])
        """
        # Step 1. [2, 5, 3] -> [2, 7, 10]
        cu_num_tokens = np.cumsum(num_tokens, dtype=cumsum_dtype)
        total_num_tokens = cu_num_tokens[-1]
        # Step 2. [2, 7, 10] -> [0, 0, 2, 2, 2, 2, 2, 7, 7, 7]
        cumsums_offsets = np.repeat(cu_num_tokens - num_tokens, num_tokens)
        # Step 3. [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        arange = self.arange_np[:total_num_tokens] - cumsums_offsets

        return cu_num_tokens, arange

    def _prepare_spec_decode_inputs(self, scheduler_output, logits_indices, token_ids_device, max_num_sampled_tokens):
        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            spec_decode_metadata = None
        else:
            # Get the number of draft tokens for each request.
            # Iterate over the dictionary rather than all requests since not all
            # requests have draft tokens.
            num_draft_tokens = np.zeros(logits_indices.numel(), dtype=np.int32)
            for req_id, draft_token_ids_in_req in (scheduler_output.scheduled_spec_decode_tokens.items()):
                req_idx = self.input_batch.req_id_to_index[req_id]
                if req_idx >= logits_indices.numel():
                    continue
                num_draft_tokens[req_idx] = len(draft_token_ids_in_req)

            num_sampled_tokens = num_draft_tokens + 1

            cu_num_sampled_tokens, arange = self._get_cumsum_and_arange(num_sampled_tokens, cumsum_dtype=np.int32)

            logits_indices = []
            bonus_logits_indices = []
            target_logits_indices = []
            for batch_id, n_tokens in enumerate(num_sampled_tokens):
                for i in range(n_tokens - 1):
                    logits_indices.append(batch_id * max_num_sampled_tokens + i)
                    target_logits_indices.append(batch_id * max_num_sampled_tokens + i)
                bonus_logits_indices.append(batch_id * max_num_sampled_tokens + n_tokens - 1)
                logits_indices.append(batch_id * max_num_sampled_tokens + n_tokens - 1)
                if n_tokens < max_num_sampled_tokens:
                    logits_indices.extend([-1] * (max_num_sampled_tokens - n_tokens))
                    target_logits_indices.extend([-1] * (max_num_sampled_tokens - n_tokens))
            logits_indices = np.array(logits_indices, dtype=np.int32)
            bonus_logits_indices = np.array(bonus_logits_indices, dtype=np.int32)
            target_logits_indices = np.array(target_logits_indices, dtype=np.int32)

            cu_num_draft_tokens, arange = self._get_cumsum_and_arange(num_draft_tokens, cumsum_dtype=np.int32)

            # TODO: Optimize the CPU -> GPU copy.
            cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens).to(self.device, non_blocking=True)
            cu_num_sampled_tokens = torch.from_numpy(cu_num_sampled_tokens).to(self.device, non_blocking=True)

            ##################################################
            logits_indices = torch.from_numpy(logits_indices)
            target_logits_indices_device = \
                torch.from_numpy(target_logits_indices).to(
                self.device, non_blocking=True)
            bonus_logits_indices_device = \
                torch.from_numpy(bonus_logits_indices).to(
                self.device, non_blocking=True)
            draft_token_ids = token_ids_device[target_logits_indices_device + 1]

            spec_decode_metadata = SpecDecodeMetadata(
                draft_token_ids=draft_token_ids,
                num_draft_tokens=num_draft_tokens.tolist(),
                cu_num_draft_tokens=cu_num_draft_tokens,
                cu_num_sampled_tokens=cu_num_sampled_tokens,
                target_logits_indices=target_logits_indices_device,
                bonus_logits_indices=bonus_logits_indices_device,
                logits_indices=logits_indices,
            )
        return logits_indices, spec_decode_metadata

    def _prepare_input_ids(self,
                           scheduler_output: "SchedulerOutput",
                           return_index: bool = False) -> Optional[torch.Tensor]:
        """Prepare the input IDs for the current batch.

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens on the
        GPU need to be copied into the corresponding slots into input_ids."""

        if self.input_batch.prev_sampled_token_ids is None:
            return None

        # Compute cu_num_tokens from scheduler_output
        req_ids = self.input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
        num_scheduled_tokens = np.array(tokens, dtype=np.int32)
        cu_num_tokens, arange = self._get_cumsum_and_arange(num_scheduled_tokens)

        # Async scheduling case, where some decode requests from the previous
        # iteration won't have entries in input_ids_cpu and need to be copied
        # on the GPU from prev_sampled_token_ids.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        assert prev_req_id_to_index is not None
        flattened_indices = []
        prev_common_req_indices = []
        indices_match = True
        max_flattened_index = -1
        for req_id, cur_index in self.input_batch.req_id_to_index.items():
            if (self.input_batch.prev_sampled_token_ids_invalid_indices is not None
                    and req_id in self.input_batch.prev_sampled_token_ids_invalid_indices):
                # This request was in the previous batch but its
                # prev_sampled_token_ids is invalid
                continue
            if (prev_index := prev_req_id_to_index.get(req_id)) is not None:
                prev_common_req_indices.append(prev_index)
                # We need to compute the flattened input_ids index of the
                # last token in each common request.
                flattened_index = cu_num_tokens[cur_index].item() - 1
                flattened_indices.append(flattened_index)
                indices_match &= (prev_index == flattened_index)
                max_flattened_index = max(max_flattened_index, flattened_index)
        num_commmon_tokens = len(flattened_indices)
        if num_commmon_tokens == 0:
            # No requests in common with the previous iteration
            # So input_ids_cpu will have all the input ids.
            return None

        prev_sampled_token_ids = self.input_batch.prev_sampled_token_ids

        if indices_match and max_flattened_index == (num_commmon_tokens - 1):
            # Common-case optimization: the batch is unchanged
            # and no reordering happened.
            # The indices are both the same permutation of 0..N-1
            self.input_ids_hpu[:len(flattened_indices)].copy_(prev_sampled_token_ids[:len(flattened_indices)])
            return None
        # Upload the index tensors asynchronously
        # so the scatter can be non-blocking
        input_ids_index_tensor = torch.tensor(flattened_indices, dtype=torch.int64).to(self.device, non_blocking=True)
        if prev_sampled_token_ids.size(0) <= len(prev_common_req_indices):
            prev_common_req_indices = prev_common_req_indices[:prev_sampled_token_ids.size(0)]
        prev_common_req_indices_tensor = torch.tensor(prev_common_req_indices, dtype=torch.int64).to(self.device,
                                                                                                     non_blocking=True)
        self.input_ids_hpu.scatter_(dim=0,
                                    index=input_ids_index_tensor,
                                    src=prev_sampled_token_ids[prev_common_req_indices_tensor])

        # When batch is reordered, we need to return the input_ids_index_tensor instead of rely on
        # num_decodes to get the correct input ids to update
        if return_index:
            return input_ids_index_tensor
        return None

    def _prepare_inputs(
        self,
        scheduler_output: "SchedulerOutput",
        num_prefills,
        num_decodes,
        warmup=False,
    ):

        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0

        num_reqs = num_prefills + num_decodes

        ###############################################
        # NOTE(Chendi): Follow GPU_Model_Runner to use set global
        # self.input_ids_cpu and self.positions_cpu
        req_ids = self.input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
        num_scheduled_tokens = np.array(tokens, dtype=np.int32)
        req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
        positions_np = self.positions_np[:total_num_scheduled_tokens]
        cu_num_tokens, arange = self._get_cumsum_and_arange(num_scheduled_tokens)
        np.add(self.input_batch.num_computed_tokens_cpu[req_indices], arange, out=positions_np)
        token_indices = (positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1])
        torch.index_select(self.input_batch.token_ids_cpu_tensor.flatten(),
                           0,
                           torch.from_numpy(token_indices),
                           out=self.input_ids_cpu[:total_num_scheduled_tokens])
        ###############################################

        # Get the number of scheduled tokens for each request.
        # TODO: The Python loop can be slow. Optimize.
        num_scheduled_tokens = []
        num_prompt_tokens = []
        for idx, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            assert req_id is not None
            seq_num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            seq_num_prompt_tokens = self.input_batch.num_prompt_tokens[idx]
            num_scheduled_tokens.append(seq_num_scheduled_tokens)
            num_prompt_tokens.append(seq_num_prompt_tokens)
        return (self._prepare_prefill_inputs(num_prefills, num_decodes, num_scheduled_tokens),
                self._prepare_decode_inputs(num_decodes, num_scheduled_tokens, scheduler_output))

    def _seq_len(self, attn_metadata):
        return attn_metadata.seq_len()

    def _num_blocks(self, attn_metadata):
        return attn_metadata.num_blocks()

    def _check_config(self, batch_size, seq_len, num_blocks, attn_metadata, warmup_mode):
        cfg: tuple[Any, ...] | None = None
        phase = "prompt" if attn_metadata.is_prompt else "decode"
        cfg = (phase, batch_size, seq_len, num_blocks)
        mamba_spec_store_indices = getattr(attn_metadata, "mamba_spec_store_indices", None)
        if mamba_spec_store_indices is not None:
            # Same token rows, different mamba graphs: bs requests x T tokens.
            cfg += (mamba_spec_store_indices.size(-1), )
        if self.debug_fwd:
            self.debug_fwd(cfg)
        seen = cfg in self.seen_configs
        self.seen_configs.add(cfg)
        if not seen and not warmup_mode:
            logger.warning("Configuration: %s was not warmed-up!", cfg)

    def _execute_model_generic(self,
                               token_ids,
                               position_ids,
                               attn_metadata,
                               logits_indices,
                               kv_caches,
                               lora_logits_mask,
                               lora_mask,
                               warmup_mode=False,
                               inputs_embeds=None,
                               model_mm_kwargs=None):
        # FORWARD.
        batch_size = token_ids.size(0)
        seq_len = self._seq_len(attn_metadata)
        num_blocks = self._num_blocks(attn_metadata)
        self._check_config(batch_size, seq_len, num_blocks, attn_metadata, warmup_mode)
        additional_kwargs = {}
        if htorch.utils.internal.is_lazy():
            use_graphs = self._use_graphs(attn_metadata, batch_size)
            additional_kwargs.update({"bypass_hpu_graphs": not use_graphs})
        else:
            # no hpu graphs for t.compile?
            use_graphs = False
        if self.model_has_chunked_attention:
            additional_kwargs.update({"model_has_chunked_attention": True})
        if not self.is_first_pp_rank:
            additional_kwargs["intermediate_tensors"] = self._pp_recv_intermediate_tensors(token_ids, warmup_mode)
        trimmed_attn_metadata = trim_attn_metadata(attn_metadata)
        if self.is_driver_worker:
            model_event_name = ("model_forward_"
                                f"bs{batch_size}_"
                                f"seq{seq_len}_"
                                f"ctx{num_blocks}_"
                                f"graphs{'T' if use_graphs else 'F'}")
        else:
            model_event_name = 'model_executable'
        with self.profiler.record_event('internal', model_event_name):
            hidden_states = self.model.forward(input_ids=token_ids,
                                               positions=position_ids,
                                               attn_metadata=trimmed_attn_metadata,
                                               kv_caches=kv_caches,
                                               inputs_embeds=inputs_embeds,
                                               model_mm_kwargs=model_mm_kwargs,
                                               lora_mask=lora_mask,
                                               **additional_kwargs)
        if not self.is_last_pp_rank:
            # The next PP rank continues this forward pass and computes the logits.
            assert isinstance(hidden_states, IntermediateTensors)
            if not warmup_mode:
                # Received by the next rank before its forward pass of the same batch (_pp_recv_intermediate_tensors).
                get_pp_group().send_tensor_dict(hidden_states.tensors, all_gather_group=get_tp_group())
            return None, None, None, None
        # NOTE(kzawora): returning hidden_states is required in prompt logprobs
        # scenarios, as they will do logit processing on their own
        if self.use_aux_hidden_state_outputs:
            non_flattened_hidden_states, aux_hidden_states = hidden_states
            hidden_states = non_flattened_hidden_states
        else:
            non_flattened_hidden_states = hidden_states
            aux_hidden_states = None

        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = hidden_states[logits_indices]
        LoraMask.setLoraMask(lora_logits_mask)
        with self.profiler.record_event('internal', ('compute_logits'
                                                     f'{batch_size}_'
                                                     f'seq{seq_len}_ctx'
                                                     f'{num_blocks}')):
            logits = self.model.compute_logits(hidden_states)
        return non_flattened_hidden_states, aux_hidden_states, \
            hidden_states, logits

    def _pp_recv_intermediate_tensors(self, token_ids: torch.Tensor, warmup_mode: bool) -> IntermediateTensors:
        """The previous PP rank's output for this forward pass.

        All ranks build the same batches from the same scheduler output and run their forward passes in the same
        order, so each forward pass receives what the previous rank sent for it. Warmup and dummy runs do not
        communicate (each rank runs them on its own, as upstream dummy runs do): they get zeros.

        Both get the token layout the model gives its input ids ([batch, seq] or flattened), whatever layout the
        previous stage's last layer left them in (HPU DeepSeek-V2 MoE layers flatten hidden_states), so that the
        shapes at runtime are the warmed-up ones.
        """
        if self._pp_token_specs is None:
            template = self.model.make_empty_intermediate_tensors(batch_size=1,
                                                                  dtype=self.model_config.dtype,
                                                                  device=self.device)
            self._pp_token_specs = {k: (v.shape[1:], v.dtype) for k, v in template.tensors.items()}
        tokens = (token_ids.numel(), ) if get_config().flatten_input else tuple(token_ids.shape)
        if warmup_mode:
            tensors = {
                k: torch.zeros(*tokens, *shape, dtype=dtype, device=self.device)
                for k, (shape, dtype) in self._pp_token_specs.items()
            }
        else:
            received = get_pp_group().recv_tensor_dict(all_gather_group=get_tp_group())
            assert received is not None and received.keys() <= self._pp_token_specs.keys(), \
                f"unexpected intermediate tensors {sorted(received or ())}, expected {sorted(self._pp_token_specs)}"
            tensors = {k: v.reshape(*tokens, *self._pp_token_specs[k][0]) for k, v in received.items()}
        return IntermediateTensors(tensors)

    def _get_prompt_logprobs_dict(
        self,
        prefill_hidden_states: dict[str, torch.Tensor],
        scheduler_output: "SchedulerOutput",
    ) -> dict[str, Optional[LogprobsTensors]]:
        """Compute prompt logprobs for prefill requests.

        Args:
            prefill_hidden_states: Dict mapping req_id to the full
                (non-flattened) hidden states from the prefill forward pass.
                Each tensor has shape [1, seq_len, hidden_dim] or
                [seq_len, hidden_dim].
            scheduler_output: The scheduler output containing
                num_scheduled_tokens per request.

        Returns:
            Dict mapping req_id to LogprobsTensors for completed prefills.
        """
        num_prompt_logprobs_dict = self.input_batch.num_prompt_logprobs
        if not num_prompt_logprobs_dict:
            return {}

        in_progress_dict = self.input_batch.in_progress_prompt_logprobs_cpu
        prompt_logprobs_dict: dict[str, Optional[LogprobsTensors]] = {}

        # Since prompt logprobs are a rare feature, prioritize simple,
        # maintainable loop over optimal performance.
        completed_prefill_reqs = []
        for req_id, num_prompt_logprobs in num_prompt_logprobs_dict.items():
            if req_id not in prefill_hidden_states:
                continue

            num_tokens = scheduler_output.num_scheduled_tokens[req_id]

            # Get metadata for this request.
            request = self.requests[req_id]
            if request.prompt_token_ids is None:
                # Prompt logprobs is incompatible with prompt embeddings
                continue

            num_prompt_tokens = len(request.prompt_token_ids)
            prompt_token_ids = torch.tensor(request.prompt_token_ids).to(self.device, non_blocking=True)

            # Set up target LogprobsTensors object.
            logprobs_tensors = in_progress_dict.get(req_id)
            if not logprobs_tensors:
                # Create empty logprobs CPU tensors for the entire prompt.
                # If chunked, we'll copy in slice by slice.
                logprobs_tensors = LogprobsTensors.empty_cpu(num_prompt_tokens - 1, num_prompt_logprobs + 1)
                in_progress_dict[req_id] = logprobs_tensors

            # Determine number of logits to retrieve.
            start_idx = request.num_computed_tokens
            start_tok = start_idx + 1
            num_remaining_tokens = num_prompt_tokens - start_tok
            if num_tokens <= num_remaining_tokens:
                # This is a chunk, more tokens remain.
                # In the == case, there are no more prompt logprobs to
                # produce but we want to defer returning them to the next
                # step where we have new generated tokens to return.
                num_logits = num_tokens
            else:
                # This is the last chunk of prompt tokens to return.
                num_logits = num_remaining_tokens
                completed_prefill_reqs.append(req_id)
                prompt_logprobs_dict[req_id] = logprobs_tensors

            if num_logits <= 0:
                # This can happen for the final chunk if we prefilled
                # exactly (num_prompt_tokens - 1) tokens for this request
                # in the prior step.
                continue

            # Get the logits corresponding to this req's prompt tokens.
            # HPU does one prefill at a time so the hidden states tensor
            # has the full sequence for this request.
            hs = prefill_hidden_states[req_id]
            if hs.dim() == 3:
                hs = hs.squeeze(0)  # [seq_len, hidden_dim]
            prompt_hidden_states = hs[:num_logits]
            logits = self.model.compute_logits(prompt_hidden_states)

            # Get the "target" tokens for each index. For prompt at index i,
            # the token at prompt index i+1 is the "sampled" token we want
            # to gather the logprob for.
            tgt_token_ids = prompt_token_ids[start_tok:start_tok + num_logits]

            # Compute prompt logprobs.
            logprobs = self.sampler.compute_logprobs(logits)
            gathered = self._gather_prompt_logprobs_hpu(logprobs, num_prompt_logprobs, tgt_token_ids)

            # Transfer HPU->CPU async.
            chunk_slice = slice(start_idx, start_idx + num_logits)
            logprobs_tensors.logprob_token_ids[chunk_slice].copy_(gathered.logprob_token_ids, non_blocking=True)
            logprobs_tensors.logprobs[chunk_slice].copy_(gathered.logprobs, non_blocking=True)
            logprobs_tensors.selected_token_ranks[chunk_slice].copy_(gathered.selected_token_ranks, non_blocking=True)

        # Remove requests that have completed prefill from the batch
        # num_prompt_logprobs_dict.
        for req_id in completed_prefill_reqs:
            del num_prompt_logprobs_dict[req_id]
            in_progress_dict.pop(req_id, None)

        # Must synchronize the non-blocking HPU->CPU transfers.
        if prompt_logprobs_dict:
            torch.hpu.synchronize()

        return prompt_logprobs_dict

    def _gather_prompt_logprobs_hpu(
        self,
        logprobs: torch.Tensor,
        num_prompt_logprobs: int,
        token_ids: torch.Tensor,
    ) -> LogprobsTensors:
        # Keep the HPU prompt-logprobs path local to vllm-gaudi and avoid
        # upstream symbolic batch markers that Habana compilation cannot lower.
        topk_logprobs, topk_indices = torch.topk(logprobs, num_prompt_logprobs, dim=-1)

        token_ids = token_ids.unsqueeze(-1)
        token_logprobs = logprobs.gather(-1, token_ids)
        token_ranks = (logprobs >= token_logprobs).sum(-1)

        # Cast to int32 before the cat, as in patches._hpu_gather_logprobs: the
        # int64 cat -> int32 cast chain can read back wrong ids on HPU.
        indices = torch.cat((token_ids.to(torch.int32), topk_indices.to(torch.int32)), dim=1)
        combined_logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)

        return LogprobsTensors(indices, combined_logprobs, token_ranks)

    @staticmethod
    def _spec_token_ids(spec_decode_metadata: SpecDecodeMetadata) -> list[list[int]]:
        """Every request's drafts of this step, one list per row of the decode batch.

        Read from the device: with async scheduling the scheduler output only
        has placeholders for them. The copy syncs the host, so this is for
        batches with penalties, bad words or a thinking budget only.
        """
        num_draft_tokens = spec_decode_metadata.num_draft_tokens
        drafts = spec_decode_metadata.draft_token_ids.view(len(num_draft_tokens), -1).tolist()
        return [row[:n] for row, n in zip(drafts, num_draft_tokens)]

    @staticmethod
    def _spec_decode_logits_rows(req_ids: list[str],
                                 spec_decode_metadata: SpecDecodeMetadata) -> dict[str, tuple[int, int]]:
        """Each decode request's first logits row and its number of positions.

        Every request has max_num_draft_tokens + 1 logits rows; the positions
        it samples are its drafts and then the bonus token.
        """
        num_draft_tokens = spec_decode_metadata.num_draft_tokens
        width = len(spec_decode_metadata.logits_indices) // len(num_draft_tokens)
        return {req_id: (i * width, num_draft_tokens[i] + 1) for i, req_id in enumerate(req_ids)}

    def _build_logprobs_output(
        self,
        logprobs_segments: list[tuple[list[str], LogprobsTensors | None]],
        num_output_rows: int,
        spec_logprobs: Optional[tuple[list[str], LogprobsTensors, torch.Tensor]] = None,
    ) -> LogprobsLists | None:
        """Build a combined LogprobsLists from logprobs collected across
        multiple sampler calls (e.g. separate prefill/decode sampling).

        Args:
            logprobs_segments: list of (req_ids, logprobs_tensors) pairs.
                Each pair maps sampler output rows to request IDs.
                logprobs_tensors may be None if no logprobs were computed.
            num_output_rows: total number of rows in the output array
                (typically max_req_index + 1).
            spec_logprobs: speculative decoding's (req_ids, logprobs_tensors,
                sampled_token_ids): max_num_draft_tokens + 1 rows per request,
                and its sampled ids, PLACEHOLDER_TOKEN_ID after the valid ones.

        Returns:
            Combined LogprobsLists or None if no logprobs were requested.
            With spec_logprobs, one row per generated token, request by request
            (cu_num_generated_tokens), as the scheduler slices them.
        """
        # Collect only segments that have logprobs data
        active_segments: list[tuple[list[str], LogprobsTensors]] = [(req_ids, lp) for req_ids, lp in logprobs_segments
                                                                    if lp is not None]
        if spec_logprobs is not None:
            return self._build_spec_logprobs_output(active_segments, num_output_rows, *spec_logprobs)
        if not active_segments:
            return None

        # Segments differ in width when logprob_token_ids rows are in some of them only. Each request reads its own
        # first columns, so narrower rows are padded like the sampler pads: token id 0, logprob -inf.
        num_cols = max(lp.logprob_token_ids.shape[1] for _, lp in active_segments)

        # Pre-allocate output arrays
        combined_token_ids = np.zeros((num_output_rows, num_cols), dtype=np.int64)
        combined_logprobs = np.zeros((num_output_rows, num_cols), dtype=np.float32)
        combined_ranks = np.zeros(num_output_rows, dtype=np.int64)

        # Transfer each segment to CPU and scatter into output arrays
        for req_ids, lp_tensors in active_segments:
            lp_lists = lp_tensors.tolists()
            width = lp_lists.logprob_token_ids.shape[1]
            for i, req_id in enumerate(req_ids):
                idx = self.input_batch.req_id_to_index[req_id]
                combined_token_ids[idx, :width] = lp_lists.logprob_token_ids[i]
                combined_logprobs[idx, :width] = lp_lists.logprobs[i]
                combined_logprobs[idx, width:] = float("-inf")
                combined_ranks[idx] = lp_lists.sampled_token_ranks[i]

        return LogprobsLists(combined_token_ids, combined_logprobs, combined_ranks)

    def _build_spec_logprobs_output(
        self,
        segments: list[tuple[list[str], LogprobsTensors]],
        num_output_rows: int,
        spec_req_ids: list[str],
        spec_logprobs_tensors: LogprobsTensors,
        spec_sampled_token_ids: torch.Tensor,
    ) -> LogprobsLists:
        """LogprobsLists with a step of speculative decoding in it.

        A request of the other segments generates one token, a decode request
        of the speculative step its accepted drafts plus one: the valid
        positions of its row of spec_sampled_token_ids, whose logprobs are its
        first rows of spec_logprobs_tensors. Request indices without a token
        get no rows. Counting the valid positions syncs the host.
        """
        width = spec_sampled_token_ids.shape[1]
        num_valid = (spec_sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1).tolist()
        # Request index -> (start, count, lists) of its rows.
        rows: dict[int, tuple[int, int, LogprobsLists]] = {}
        for req_ids, lp_tensors in segments:
            lp_lists = lp_tensors.tolists()
            for i, req_id in enumerate(req_ids):
                rows[self.input_batch.req_id_to_index[req_id]] = (i, 1, lp_lists)
        spec_lists = spec_logprobs_tensors.tolists()
        for i, req_id in enumerate(spec_req_ids):
            rows[self.input_batch.req_id_to_index[req_id]] = (i * width, num_valid[i], spec_lists)

        ordered = [rows[idx] for idx in range(num_output_rows) if idx in rows]
        cu_num_generated_tokens = [0]
        for idx in range(num_output_rows):
            cu_num_generated_tokens.append(cu_num_generated_tokens[-1] + (rows[idx][1] if idx in rows else 0))

        def gather(name: str) -> np.ndarray:
            return np.concatenate([getattr(lists, name)[start:start + n]
                                   for start, n, lists in ordered] + [getattr(spec_lists, name)[:0]])

        return LogprobsLists(gather("logprob_token_ids"), gather("logprobs"), gather("sampled_token_ranks"),
                             cu_num_generated_tokens)

    def _is_quant_with_inc(self):
        quant_config = os.getenv("QUANT_CONFIG", None) is not None
        return (self.model_config.quantization == "inc" or quant_config)

    @staticmethod
    def _sorted_grammar_bitmask(grammar_output: GrammarOutput, num_logits_rows: int,
                                rows: dict[str, tuple[int, int]]) -> tuple[np.ndarray, list[int]]:
        """The scheduler's grammar bitmask laid out on the rows of a logits tensor.

        The scheduler gives every structured output request a block of the same
        number of rows, in structured_output_request_ids order: one for each
        position the step samples, its drafts and then the bonus token. rows
        maps a request to its first logits row and its number of positions;
        requests without logits rows here (prefill chunks that sample nothing)
        are skipped. Rows of other requests allow every token.

        Returns:
            The [num_logits_rows, bitmask width] bitmask and the masked rows.
        """
        grammar_bitmask = grammar_output.grammar_bitmask
        req_ids = grammar_output.structured_output_request_ids
        stride = grammar_bitmask.shape[0] // len(req_ids)
        sorted_bitmask = np.full(shape=(num_logits_rows, grammar_bitmask.shape[1]),
                                 fill_value=-1,
                                 dtype=grammar_bitmask.dtype)
        out_indices: list[int] = []
        for i, req_id in enumerate(req_ids):
            if req_id not in rows:
                continue
            first, num_positions = rows[req_id]
            sorted_bitmask[first:first + num_positions] = grammar_bitmask[i * stride:i * stride + num_positions]
            out_indices.extend(range(first, first + num_positions))
        return sorted_bitmask, out_indices

    # modified from: vllm/v1/worker/gpu_model_runner.py at vLLM 19b927e52d (file removed upstream)
    def apply_grammar_bitmask(
        self,
        grammar_output: GrammarOutput,
        logits: torch.Tensor,
        rows: dict[str, tuple[int, int]],
    ):
        """Mask the tokens the grammars do not allow, in place.

        rows maps each request with logits rows here to its first row and its
        number of positions (see _sorted_grammar_bitmask).
        """
        sorted_bitmask, out_indices = self._sorted_grammar_bitmask(grammar_output, logits.shape[0], rows)
        # xgrammar's CPU kernel (see below) takes the bitmask and the row
        # indices on the host. All rows masked: no indices needed.
        grammar_bitmask = torch.from_numpy(sorted_bitmask)
        indices = None if len(out_indices) == logits.shape[0] else out_indices

        # Force use of the torch.compile implementation from xgrammar to work
        # around issues with the Triton kernel in concurrent structured output
        # scenarios. See PR #19565 and issues #19493, #18376 for details.

        # NOTE(tianmu-li): xgr_torch_compile uses torch.inductor by default.
        # Have to use the CPU backend, which has its overhead.
        logits_cpu = logits.cpu().to(torch.float32)
        xgr_cpu.apply_token_bitmask_inplace_cpu(logits_cpu, grammar_bitmask, indices=indices)
        logits.copy_(logits_cpu.to(self.device, non_blocking=True).to(logits.dtype))

    def _configure_lora(self, input, requests, req_ids, is_prompt):
        lora_mask = None
        lora_logits_mask = None
        if self.lora_config:
            if is_prompt:
                lora_requests = [] if req_ids else requests
                lora_ids = []
                lora_index_mapping = []
                lora_prompt_mapping = []
                for i, r_id in enumerate(req_ids):
                    lora_requests.append(requests[r_id].lora_request)
                for lora_req in lora_requests:
                    lora_id = lora_req.lora_int_id if lora_req else 0
                    lora_index_mapping += [lora_id] * (input.shape[1])
                    #TODO: This may need to change when logprobs
                    # sampling is enabled
                    lora_prompt_mapping += [lora_id]
                    lora_ids.append(lora_id)
            else:
                lora_requests = []
                # lora_ids, lora_index_mapping, lora_prompt_mapping
                # filled with 0 (indicating no lora) to account for
                # any padding
                lora_ids = [0] * input.shape[0]
                lora_index_mapping = [0] * input.shape[0]
                lora_prompt_mapping = [0] * input.shape[0]
                for i, r_id in enumerate(req_ids):
                    lora_requests.append(requests[r_id].lora_request)

                for i, lora_req in enumerate(lora_requests):
                    lora_id = lora_req.lora_int_id if lora_req else 0
                    lora_index_mapping[i] = lora_id
                    lora_prompt_mapping[i] = lora_id
                    lora_ids[i] = lora_id

            # is_prefill should always be "False" for HPU
            lora_mapping = LoRAMapping(lora_index_mapping, lora_prompt_mapping, is_prefill=False)
            self.set_active_loras(lora_requests, lora_mapping)
            lora_mask, lora_logits_mask = self.create_lora_mask(input, lora_ids, is_prompt)

        return lora_mask, lora_logits_mask

    def _run_sampling(self,
                      batch_changed: bool,
                      logits_device: torch.Tensor,
                      request_ids: Optional[list[str]] = None,
                      pad_to: Optional[int] = None,
                      logits_requests=None) -> tuple[torch.Tensor, SamplingMetadata]:
        htorch.core.mark_step()
        # Async scheduling: repair -1 placeholders before penalties read them.
        self.input_batch.update_async_output_token_ids(self._async_spec_prev_num_slots())
        sampling_metadata = self._prepare_sampling(batch_changed, request_ids, pad_to, logits_requests)
        # The compiled sampler would recompile for every new number of logprob_token_ids rows in a call.
        sampler = self.eager_sampler if sampling_metadata.logprob_token_ids else self.sampler
        sampler_output = sampler(logits=logits_device, sampling_metadata=sampling_metadata)
        htorch.core.mark_step()
        return sampler_output, sampling_metadata

    def _prepare_inputs_for_pooling(self, scheduler_output):
        """Gather inputs, positions, slot mapping, and build attn_metadata"""
        prefillInputData_list = []

        num_computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu
        num_reqs = self.input_batch.num_reqs

        # Collect token ids and scheduled lengths
        for idx, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            seq_num_scheduled = scheduler_output.num_scheduled_tokens[req_id]
            scheduled_req = scheduler_output.scheduled_new_reqs[idx]
            token_ids = torch.as_tensor(scheduled_req.prompt_token_ids, dtype=torch.long).flatten()

            pooling_params = scheduled_req.pooling_params
            ids = None
            if pooling_params:
                assert pooling_params.task is not None, ("You did not set pooling_params.task in the API")

                if (pooling_params.extra_kwargs is not None
                        and (token_types := pooling_params.extra_kwargs.get("compressed_token_type_ids")) is not None):
                    ids = (torch.arange(seq_num_scheduled) >= token_types).int()

            prefix = num_computed_tokens_cpu[idx]
            absolute_positions = prefix + np.arange(seq_num_scheduled, dtype=np.int64)
            position_ids = torch.from_numpy(absolute_positions)

            # padding
            num_context_blocks = [0]
            target_bs, target_seq, target_blocks = \
                self._get_prompt_bucketing_fn()([seq_num_scheduled], num_context_blocks)
            input_ids = pad_list(token_ids.tolist(), target_seq, itertools.repeat(-1))
            token_type_ids = None
            if ids is not None:
                token_type_ids = pad_list(ids.tolist(), target_seq, itertools.repeat(-1))
            position_ids = pad_list(position_ids.tolist(), target_seq, itertools.repeat(-1))

            if token_type_ids is not None:
                input_ids = torch.tensor(input_ids, dtype=torch.int32)
                token_type_ids = torch.tensor(token_type_ids, dtype=torch.int32)
                _encode_token_type_ids(input_ids, token_type_ids)
            slot_mapping = torch.arange(target_seq, dtype=torch.long)
            input_ids = async_h2d_copy(input_ids, dtype=torch.long)

            if ids is not None:
                token_type_ids = async_h2d_copy(token_type_ids, dtype=torch.int32)
            position_ids = async_h2d_copy(position_ids, dtype=torch.long)

            slot_mapping = async_h2d_copy(slot_mapping, dtype=torch.long)
            seq_lens_tensor = async_h2d_copy([seq_num_scheduled], dtype=torch.int32)
            context_lens_tensor = async_h2d_copy([0], dtype=torch.int32)

            attn_metadata = HPUAttentionMetadataV1.make_prefill_metadata(
                seq_lens_tensor=seq_lens_tensor,
                context_lens_tensor=context_lens_tensor,
                slot_mapping=slot_mapping,
                block_list=None,
                attn_bias=None,
                block_size=self.block_size,
            )
            attn_metadata = trim_attn_metadata(attn_metadata)
            attn_metadata = self.set_attn_bias(attn_metadata, 1, len(input_ids), self.device, self.dtype)
            prefillInputData_list.append(
                [req_id, input_ids, position_ids, seq_num_scheduled, attn_metadata, token_type_ids])
        return prefillInputData_list

    @torch.inference_mode()
    def run_defragmenter(self, scheduler_output: "SchedulerOutput", warmup_mode: bool = False):
        if not (getattr(self, 'defragmenter', None) and self.defragmenter.enabled and self.kv_caches
                and not warmup_mode):
            return

        new = {req.req_id: flatten(req.block_ids) for req in scheduler_output.scheduled_new_reqs if req.block_ids}
        #TODO: Add support for preempted blocks
        cached = {
            req_id: flatten(new_block_ids)
            for req_id, new_block_ids in zip(scheduler_output.scheduled_cached_reqs.req_ids,
                                             scheduler_output.scheduled_cached_reqs.new_block_ids) if new_block_ids
        }
        self.defragmenter.update_state(new | cached, scheduler_output.finished_req_ids)
        self.defragmenter.defragment()

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
        warmup_mode: bool = False,
    ) -> ModelRunnerOutput | None:

        self.run_defragmenter(scheduler_output, warmup_mode)

        batch_changed = self._update_states(scheduler_output)
        if not scheduler_output.total_num_scheduled_tokens:
            if not has_kv_transfer_group() or warmup_mode:
                # Return empty ModelRunnerOuptut if there's no work to do.
                return EMPTY_MODEL_RUNNER_OUTPUT
            # For D case, wait until kv finish load here. Recorded M-RoPE deltas wait for the next forward output:
            # they come from new requests, and a step that adds one always schedules tokens.
            return self.kv_connector.no_forward(scheduler_output)

        if self.is_pooling_model:
            # 1. padding input_ids and positions 2. fill attn_metadata
            prefillInputData_list = self._prepare_inputs_for_pooling(scheduler_output)
            flattened = None
            req_ids_list = []
            pooler_output_list = []
            pooling_params = self.input_batch.pooling_params
            pooling_states = self.input_batch.pooling_states
            htorch.core.mark_step()
            for i, prefillInputData in enumerate(prefillInputData_list):
                (req_id, input_ids, position_ids, num_scheduled_tokens, attn_metadata,
                 token_type_ids) = prefillInputData
                model_kwargs = {}
                if token_type_ids is not None and len(token_type_ids) > 0:
                    model_kwargs["token_type_ids"] = token_type_ids

                if not self.is_first_pp_rank:
                    model_kwargs["intermediate_tensors"] = self._pp_recv_intermediate_tensors(input_ids, warmup_mode)

                htorch.core.mark_step()
                with set_forward_context(attn_metadata, self.vllm_config):
                    hidden_states = self.model.forward(
                        input_ids=input_ids,
                        positions=position_ids,
                        **model_kwargs,
                    )
                htorch.core.mark_step()
                if not self.is_last_pp_rank:
                    # The last PP rank pools.
                    assert isinstance(hidden_states, IntermediateTensors)
                    if not warmup_mode:
                        get_pp_group().send_tensor_dict(hidden_states.tensors, all_gather_group=get_tp_group())
                    continue
                flattened = hidden_states.view(-1, hidden_states.shape[-1])

                pooling_metadata = PoolingMetadata(prompt_lens=torch.tensor([num_scheduled_tokens]),
                                                   prompt_token_ids=input_ids,
                                                   prompt_token_ids_cpu=input_ids.cpu(),
                                                   pooling_params=[pooling_params[req_id]],
                                                   pooling_states=[pooling_states[req_id]])
                num_scheduled_tokens_np = np.array([num_scheduled_tokens], dtype=np.int32)
                seq_lens_cpu = torch.tensor([num_scheduled_tokens])
                pooling_metadata.build_pooling_cursor(num_scheduled_tokens_np=num_scheduled_tokens_np,
                                                      seq_lens_cpu=seq_lens_cpu,
                                                      device=hidden_states.device)
                pooled_output = self.model.pooler(hidden_states=flattened, pooling_metadata=pooling_metadata)
                req_ids_list.append(req_id)
                pooler_output_list.append(pooled_output[0])
            htorch.core.mark_step()
            if not self.is_last_pp_rank:
                return self._non_last_pp_rank_output(scheduler_output, warmup_mode)
            pooler_output_list_cpu = [tensor.cpu() for tensor in pooler_output_list]
            assert_output_rows(req_ids_list, len(pooler_output_list_cpu))
            pooled_output = ModelRunnerOutput(
                req_ids=req_ids_list,
                pooler_output=pooler_output_list_cpu,
                sampled_token_ids=[],
                logprobs=None,
                prompt_logprobs_dict={},
            )
            return pooled_output

        self.scheduler_output = scheduler_output
        self.warmup_mode = warmup_mode
        self.batch_changed = batch_changed

        return None

    def set_attn_bias(self, attn_metadata, batch_size, seq_len, device, dtype):
        if (attn_metadata is None
                or (self.prefill_use_fusedsdpa and self.is_causal and attn_metadata.block_list is None)
                or not attn_metadata.is_prompt):
            return attn_metadata

        if attn_metadata.attn_bias is not None:
            return attn_metadata

        prefill_metadata = attn_metadata

        seq_lens_t = prefill_metadata.seq_lens_tensor
        context_lens_t = prefill_metadata.context_lens_tensor
        query_lens_t = seq_lens_t - context_lens_t

        block_list = attn_metadata.block_list
        max_context_len = (block_list.size(-1) // batch_size if block_list is not None else 0)
        block_size = getattr(prefill_metadata, "block_size", self.block_size)
        max_context_len = max_context_len * block_size
        past_mask = torch.arange(0, max_context_len, dtype=torch.int32, device=device)
        past_mask = (past_mask.view(1, -1).expand(batch_size, -1).ge(context_lens_t.view(-1, 1)).view(
            batch_size, 1, -1).expand(batch_size, seq_len, -1).view(batch_size, 1, seq_len, -1))

        len_mask = (torch.arange(0, seq_len, device=device, dtype=torch.int32).view(1, seq_len).ge(
            query_lens_t.unsqueeze(-1)).view(batch_size, 1, 1, seq_len))
        if self.is_causal:
            attn_mask = torch.triu(torch.ones((batch_size, 1, seq_len, seq_len), device=device, dtype=torch.bool),
                                   diagonal=1)
        else:
            attn_mask = torch.zeros((batch_size, 1, seq_len, seq_len), device=device, dtype=torch.bool)
        if self.is_pooling_model:
            len_mask_v = len_mask.view(batch_size, 1, seq_len, 1)
            mask = attn_mask.logical_or(len_mask).logical_or(len_mask_v)
            off_value = -3E38  # small number, avoid nan and overflow
            if dtype == torch.float16:
                off_value = -63000  # a small value close to float16.min
        else:
            mask = attn_mask.logical_or(len_mask)  # no need for len_mask_v as decode overwrites it
            off_value = -math.inf

        mask = torch.concat((past_mask, mask), dim=-1)
        attn_bias = (torch.zeros_like(mask, dtype=dtype).masked_fill_(mask, off_value))
        attn_metadata = custom_tuple_replace(prefill_metadata, "TrimmedAttentionMetadata", attn_bias=attn_bias)
        return attn_metadata

    def _build_logitsprocs(self, max_num_reqs: int) -> LogitsProcessors:
        """The logits processors for an input batch of max_num_reqs rows: min_p keeps max_num_seqs rows of state."""
        vllm_config = self.vllm_config
        if max_num_reqs != vllm_config.scheduler_config.max_num_seqs:
            vllm_config = copy.copy(vllm_config)
            vllm_config.scheduler_config = copy.copy(vllm_config.scheduler_config)
            vllm_config.scheduler_config.max_num_seqs = max_num_reqs
        return build_logitsprocs(vllm_config, self.device, self.pin_memory, self.is_pooling_model,
                                 self.vllm_config.model_config.logits_processors)

    def _ensure_decodes_first(self, scheduler_output: "SchedulerOutput"):
        num_reqs = self.input_batch.num_reqs
        while True:
            # Find the first prompt index
            first_prompt_index = None
            for i in range(num_reqs):
                if self._is_prompt(i, scheduler_output):
                    first_prompt_index = i
                    break
            if first_prompt_index is None:
                break

            # Find the last decode index
            last_decode_index = None
            for i in reversed(range(num_reqs)):
                if not self._is_prompt(i, scheduler_output):
                    last_decode_index = i
                    break
            if last_decode_index is None:
                break

            # Sanity
            assert first_prompt_index != last_decode_index

            # Check if done
            if first_prompt_index > last_decode_index:
                break

            # Swap
            self.input_batch.swap_states(first_prompt_index, last_decode_index)

    @torch.inference_mode()
    def sample_tokens(self, grammar_output: "GrammarOutput | None") -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.scheduler_output is None:
            # execute_model returned early (no scheduled tokens, or a pooling model): nothing to sample.
            return None  # noqa
        scheduler_output = self.scheduler_output
        warmup_mode = self.warmup_mode
        self.scheduler_output = None
        self.warmup_mode = False

        # NOTE(kzawora): Since scheduler doesn't differentiate between prefills
        # and decodes, we must handle mixed batches. In _update_states we make
        # sure that first self.input_batch.num_decodes requests are decodes,
        # and remaining ones until the end are prefills. _update_states also
        # handles changes in request cache based on scheduler outputs and
        # previous iterations (e.g. keeping block tables and context lengths up
        # to date, creating, pruning and updating request caches,
        # and some more stuff)

        # If num_decodes == self.input_batch.num_reqs, then batch is all decode, and only a single decode forward pass will be executed in this method. # noqa
        # If num_decodes == 0, then batch is all prefill, and only prefill forward passes will be executed  in this method. # noqa
        # If neither apply, then batch is mixed, and both prefill and decode forward passes will be executed in this method. # noqa

        # First, we will execute all decodes (if any) in a single batch,
        # then we'll execute prefills in batches of up to max_prefill_batch_size elements. # noqa
        # All shapes used in forward passes are bucketed appropriately to mitigate risk of graph recompilations. # noqa

        # We perform sampling directly after executing each forward pass
        # Everything is done asynchronously - the only sync point is the place
        # where we copy the generated tokens back to the host.

        # Example: If a batch has 6 requests, 3 prefills and 3 decodes, the unprocessed sequences in batch will be laid as follows: # noqa
        # [D0, D1, D2, P0, P1, P2]
        # If we assume max_prefill_batch_size=2, the flow of this method will look as follows: # noqa
        # prepare_inputs: bucket [D0, D1, D2] -> [D0, D1, D2, 0] (BS=4 bucket, 1 seq padding) # noqa
        # prepare_inputs: bucket [P0, P1, P2] -> [P0, P1], [P2] (BS=2 + BS=1 bucket, no seqs padding) # noqa
        # decode forward pass BS4 [D0, D1, D2, 0]
        # decode compute_logits BS4 [D0, D1, D2, 0]
        # decode sampler BS4 [D0, D1, D2, 0] -> [tokD0, tokD1, tokD2, 0]
        # prefill[iter 0] forward pass BS2 [P0, P1]
        # prefill[iter 0] compute_logits BS2 [P0, P1]
        # prefill[iter 0] sampler BS2 [P0, P1] -> [tokP0, tokP1]
        # prefill[iter 1] forward pass BS1 [P0, P1]
        # prefill[iter 1] compute_logits BS1 [P0, P1]
        # prefill[iter 1] sampler BS1 [P0, P1] -> [tokP2]
        # prefill concat sampler results [tokP0, tokP1], [tokP2] -> [tokP0, tokP1, tokP2] # noqa
        # Join the prefill and decode on device into [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2] # noqa
        # Transfer [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2] to CPU
        # On CPU, sanitize [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2] -> [tokD0, tokD1, tokD2, tokP0, tokP1, tokP2] # noqa
        # Return [tokD0, tokD1, tokD2, tokP0, tokP1, tokP2]

        # Example2: Same thing, but with max_prefill_batch_size=4:
        # prepare_inputs: bucket [D0, D1, D2] -> [D0, D1, D2, 0] (BS=4 bucket, 1 seq padding) # noqa
        # prepare_inputs: bucket [P0, P1, P2] -> [P0, P1, P2, 0] (BS=4 bucket, 1 seq padding) # noqa
        # decode forward pass BS4 [D0, D1, D2, 0]
        # decode compute_logits BS4 [D0, D1, D2, 0]
        # decode sampler BS4 [D0, D1, D2, 0] -> [tokD0, tokD1, tokD2, 0]
        # prefill[iter 0] forward pass BS4 [P0, P1, P2, 0]
        # prefill[iter 0] compute_logits BS4 [P0, P1, P2, 0]
        # prefill[iter 0] sampler BS4 [P0, P1, P2, 0] -> [tokP0, tokP1, tokP2, 0] # noqa
        # Join the prefill and decode on device into [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2, 0] # noqa
        # Transfer [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2, 0] to CPU
        # On CPU, sanitize [tokD0, tokD1, tokD2, 0, tokP0, tokP1, tokP2, 0] -> [tokD0, tokD1, tokD2, tokP0, tokP1, tokP2] # noqa
        # Return [tokD0, tokD1, tokD2, tokP0, tokP1, tokP2]

        batch_changed = self.batch_changed
        # If necessary, swap decodes/prompts to have all decodes on the start.
        # Use the method form (not a module-level helper) so that the
        # partitioning predicate matches `_is_prompt()` exactly, including
        # preempted-prompt, decoder-only, and spec-decode cases.
        self._ensure_decodes_first(scheduler_output)
        # When spec-decode is not configured, sort multi-token catch-up
        # decode requests to the end of the decode region so that
        # _get_prompts_and_decodes routes them through the prefill path,
        # preventing bucket overflow and Habana workspace OOM.
        if not self.vllm_config.speculative_config:
            ensure_multi_token_decodes_last(self.input_batch, scheduler_output.num_scheduled_tokens)
        # Run prompts in order of context length, so that no prompt reads a
        # prefix-cache hit before the request computing it has written it.
        if self.use_prefix_caching:
            sort_prompts_by_context(self.input_batch, self._get_num_decodes(scheduler_output))
        # The batch rows are final for this step: hand the changes to the logits processors.
        self.input_batch.update_logitsprocs()
        # Prepare prompts/decodes info
        pd_info = self._get_prompts_and_decodes(scheduler_output)
        num_decodes = len(pd_info.decode_req_ids)
        num_prefills = len(pd_info.prompt_req_ids)
        num_reqs = num_decodes + num_prefills
        if self.use_async_scheduling:
            self.invalid_req_indices = []
        with self.profiler.record_event('internal', 'prepare_input_tensors'):
            prefill_input_data, decode_input_data = self._prepare_inputs(scheduler_output, num_prefills, num_decodes,
                                                                         warmup_mode)
        prefill_data, \
            dummy_prefill_input_data_batches_across_dp = prefill_input_data
        num_pad_prefill_batch_across_dp = \
            0 if dummy_prefill_input_data_batches_across_dp is None \
            else len(dummy_prefill_input_data_batches_across_dp.request_ids)
        decode_data, dummy_decode_input_data_across_dp = decode_input_data
        # Stays None in a step that only runs partial prefill chunks (no logits).
        sampling_metadata = None
        prefill_sampled_token_ids = []
        prefill_sampled_requests = []
        decode_sampled_token_ids = []
        decode_sampled_requests = []
        # Logprobs tracking: collect (req_ids, logprobs_tensors) segments
        # from each sampling call to combine at the end.
        logprobs_segments: list[tuple[list[str], LogprobsTensors | None]] = []
        # Speculative decoding: (decode req_ids, logprobs, sampled token ids),
        # max_num_draft_tokens + 1 positions per request.
        spec_logprobs: Optional[tuple[list[str], LogprobsTensors, torch.Tensor]] = None
        #if not has_kv_transfer_group():
        #    assert not (num_prefills > 0 and num_decodes > 0)
        # skip kv_connector if dummy run
        if not warmup_mode:
            if LMCacheConnectorMetadata is not None and isinstance(scheduler_output.kv_connector_metadata,
                                                                   LMCacheConnectorMetadata):
                with set_forward_context(prefill_data.attn_metadata, self.vllm_config):
                    self.maybe_setup_kv_connector(scheduler_output)
            else:
                with set_forward_context(None, self.vllm_config):
                    self.maybe_setup_kv_connector(scheduler_output)
        finished_sending, finished_recving = set[str](), set[str]()
        invalid_block_ids: set[int] = set()

        # NOTE(Chendi): used by spec decode draft model, since we are doing
        # prefill one by one, so save hidden states as list
        non_flattened_hidden_states_prefills = []
        aux_hidden_states_prefills = []
        sample_hidden_states_prefills = []
        # Collect per-request prefill hidden states for prompt logprobs.
        prefill_hidden_states_for_logprobs: dict[str, torch.Tensor] = {}
        decode_sampled_token_ids_device = None
        # NOTE(tianmu-li): For structured output, combine logits before
        # postprocessing. Should it be done for all requests?
        self.use_structured_output = False
        spec_decode_num_tokens = None
        if grammar_output is not None:
            logits_prompt = []
            logits_decode = []
            # Decodes sampled with the prefills below, in this order.
            structured_decode_req_ids: list[str] = []
            self.use_structured_output = True

        ######################### PREFILLS #########################
        if num_prefills > 0:
            htorch.core.mark_step()
            for idx, (req_id, prompt_len, token_ids, position_ids, attn_metadata, logits_indices,
                      logits_requests) in enumerate(zip(*shallow_tuple(prefill_data))):

                # Prepare multimodal inputs if any
                inputs_embeds, model_mm_kwargs = self._get_model_mm_inputs(
                    token_ids,
                    token_ids.shape[-1],
                    scheduler_output,
                    req_id,
                )

                lora_mask, lora_logits_mask = self._configure_lora(token_ids, self.requests, req_id, True)

                self.event_start = self.profiler.get_timestamp_us()
                self.profiler.start("internal", "prefill")

                htorch.core.mark_step()
                non_flattened_hidden_states, aux_hidden_states, \
                    sample_hidden_states, logits_device = \
                    self._execute_model_generic(
                        token_ids, position_ids, attn_metadata, logits_indices,
                        self.kv_caches,
                        lora_logits_mask,
                        lora_mask,
                        inputs_embeds=inputs_embeds,
                        model_mm_kwargs=model_mm_kwargs,
                        warmup_mode=warmup_mode)
                htorch.core.mark_step()
                if not self.is_last_pp_rank:
                    # The forward pass went on to the next PP rank, which samples.
                    if self.is_driver_worker and self.profiler.enabled:
                        self.profiler.end()
                    continue
                non_flattened_hidden_states_prefills.append(non_flattened_hidden_states)
                # Collect prefill hidden states for prompt logprobs.
                # req_id is a list of request IDs in this prefill batch.
                # Some models (e.g. DeepSeek-V2) return [batch * seq, hidden];
                # restore the batch dim so [i] selects one request's tokens.
                prompt_hidden_states = non_flattened_hidden_states
                if prompt_hidden_states.dim() == 2:
                    prompt_hidden_states = prompt_hidden_states.view(*token_ids.shape, -1)
                merged_starts = None
                for i, rid in enumerate(req_id):
                    if rid in self.input_batch.num_prompt_logprobs:
                        if self.use_merged_prefill:
                            # Merged prefill packs the batch into one row, one request after another. Offsets come
                            # from host-side lengths: prompt_len is a device tensor.
                            if merged_starts is None:
                                lens = [scheduler_output.num_scheduled_tokens[r] for r in req_id]
                                merged_starts = [0, *itertools.accumulate(lens)]
                            prefill_hidden_states_for_logprobs[rid] = \
                                prompt_hidden_states[0, merged_starts[i]:merged_starts[i + 1]]
                        else:
                            prefill_hidden_states_for_logprobs[rid] = \
                                prompt_hidden_states[i]
                if self.use_aux_hidden_state_outputs:
                    aux_hidden_states_prefills.append(aux_hidden_states)
                sample_hidden_states_prefills.append(sample_hidden_states)
                # Skip separate sampling for structured output
                if self.use_structured_output:
                    # Under sync scheduling a chunk that does not finish its
                    # prompt has no rows. With speculative decoding the decodes
                    # are sampled below, so a step can have no rows to sample.
                    if logits_requests:
                        logits_prompt.append(logits_device)
                        prefill_sampled_requests.extend(logits_requests)
                else:
                    # If there are no logits, there is nothing to sample.
                    # This can happen with chunked prefill when a chunk does
                    # not complete the prompt and no logits are generated.
                    if logits_device.numel() > 0:
                        with self.profiler.record_event('internal', "sampler"):
                            sampler_output, sampling_metadata = self._run_sampling(batch_changed, logits_device, req_id,
                                                                                   logits_device.shape[0],
                                                                                   logits_requests)
                            prefill_sampled_token_ids.append(sampler_output.sampled_token_ids.flatten())
                            prefill_sampled_requests.extend(logits_requests)
                            logprobs_segments.append((list(logits_requests), sampler_output.logprobs_tensors))
                if self.is_driver_worker and self.profiler.enabled:
                    # Stop recording 'execute_model_generic' event
                    self.profiler.end()
                    event_end = self.profiler.get_timestamp_us()
                    counters = self.profiler_counter_helper.get_counter_dict(cache_config=self.cache_config,
                                                                             duration=event_end - self.event_start,
                                                                             seq_len=self._seq_len(attn_metadata),
                                                                             ctx_blocks=self._num_blocks(attn_metadata),
                                                                             batch_size_padded=token_ids.size(0),
                                                                             real_batch_size=len(req_id),
                                                                             prompt_batch_idx=idx,
                                                                             is_prompt=True)
                    self.profiler.record_counter(self.event_start, counters)

            if self.is_driver_worker and self.profiler.enabled:
                self.profiler_counter_helper.reset_prompt_seq_stats()

        if num_pad_prefill_batch_across_dp > 0:
            for idx, (req_id, prompt_len, token_ids, position_ids, attn_metadata, logits_indices,
                      logits_requests) in enumerate(zip(*shallow_tuple(dummy_prefill_input_data_batches_across_dp))):
                htorch.core.mark_step()
                _, _, _, dummy_logits_device = \
                self._execute_model_generic(
                    token_ids,
                    position_ids,
                    attn_metadata,
                    logits_indices,
                    self.kv_caches,
                    None,
                    None,
                    warmup_mode=warmup_mode)
                htorch.core.mark_step()

        ######################### DECODES #########################
        # Decodes run as one single batch with [padded_decode_bs, 1]
        if num_decodes > 0:
            assert decode_data is not None
            lora_mask, lora_logits_mask = self._configure_lora(decode_data.token_ids, self.requests,
                                                               pd_info.decode_req_ids, False)
            self.event_start = self.profiler.get_timestamp_us()
            self.profiler.start("internal", "decode")
            htorch.core.mark_step()
            non_flattened_hidden_states, aux_hidden_states, \
                sample_hidden_states, logits_device = \
                    self._execute_model_generic(
                decode_data.token_ids,
                decode_data.position_ids,
                decode_data.attn_metadata,
                decode_data.logits_indices,
                self.kv_caches,
                lora_logits_mask,
                lora_mask,
                warmup_mode=warmup_mode)
            htorch.core.mark_step()

            if not self.is_last_pp_rank:
                pass  # The forward pass went on to the next PP rank, which samples.
            elif self.use_structured_output and decode_data.spec_decode_metadata is None:
                logits_decode.append(logits_device[:num_decodes])
                decode_sampled_requests.extend(self.input_batch.req_ids[:num_decodes])
                structured_decode_req_ids = list(self.input_batch.req_ids[:num_decodes])
            else:
                with self.profiler.record_event('internal', "sampler"):
                    ##### Sampling Start #####
                    spec_decode_metadata = decode_data.spec_decode_metadata
                    if spec_decode_metadata is None:
                        sampler_output, sampling_metadata = self._run_sampling(batch_changed, logits_device,
                                                                               pd_info.decode_req_ids,
                                                                               logits_device.shape[0])
                        decode_sampled_token_ids.append(sampler_output.sampled_token_ids.flatten())
                        logprobs_segments.append((list(pd_info.decode_req_ids), sampler_output.logprobs_tensors))
                    else:
                        # The rejection sampler samples the bonus tokens itself,
                        # so its metadata needs one row per request, not per
                        # token row.
                        htorch.core.mark_step()
                        self.input_batch.update_async_output_token_ids(self._async_spec_prev_num_slots())
                        sampling_metadata = self._prepare_sampling(batch_changed,
                                                                   pd_info.decode_req_ids,
                                                                   len(spec_decode_metadata.bonus_logits_indices),
                                                                   spec_decode=True)
                        if (not sampling_metadata.no_penalties or sampling_metadata.bad_words_token_ids
                                or sampling_metadata.thinking_budget_state_holder is not None):
                            # Penalties and bad words count the drafts before a
                            # row, and all of them before the bonus token; the
                            # thinking budget counts them to place the end marker.
                            sampling_metadata = replace(sampling_metadata,
                                                        spec_token_ids=self._spec_token_ids(spec_decode_metadata))
                        if grammar_output is not None:
                            # Each draft row and the bonus row get the mask of
                            # their position, so the verification and the
                            # tokens it keeps follow the grammar.
                            self.apply_grammar_bitmask(
                                grammar_output, logits_device,
                                self._spec_decode_logits_rows(pd_info.decode_req_ids, spec_decode_metadata))
                        # Handling spec decode sampling.
                        sampler_output = self.rejection_sampler(
                            spec_decode_metadata,
                            None,  # draft_probs
                            logits_device,
                            sampling_metadata,
                        )
                        sampled_token_ids = sampler_output.sampled_token_ids
                        if sampler_output.logprobs_tensors is not None:
                            spec_logprobs = (list(pd_info.decode_req_ids), sampler_output.logprobs_tensors,
                                             sampled_token_ids)
                        if self.use_async_spec_decode:
                            # [padded_batch, K + 1], -1 after the valid tokens.
                            # Stays on the device: the next step reads it there
                            # and the scheduler gets it with the async output.
                            decode_sampled_token_ids = [sampled_token_ids]
                        else:
                            decode_sampled_token_ids = \
                                self.rejection_sampler.parse_output(
                                    sampled_token_ids,
                                    self.input_batch.vocab_size,
                            )
                            if isinstance(decode_sampled_token_ids, tuple):
                                decode_sampled_token_ids, _ = decode_sampled_token_ids
                            # Trim output in case of dummy padding
                            decode_sampled_token_ids = decode_sampled_token_ids[:num_decodes]
                            # convert decode_sampled_token_ids as list of tensor
                            spec_decode_num_tokens = [len(v) for v in decode_sampled_token_ids]
                            decode_sampled_token_ids = [
                                torch.tensor(v, device="cpu").int() for v in decode_sampled_token_ids
                            ]
                        decode_sampled_token_ids_device = \
                            sampled_token_ids.to("hpu", non_blocking=True)
                    decode_sampled_requests.extend(self.input_batch.req_ids[:num_decodes])
                    ##### Sampling End #####

            if self.is_driver_worker and self.profiler.enabled:
                # Stop recording 'execute_model' event
                self.profiler.end()
                event_end = self.profiler.get_timestamp_us()
                counters = self.profiler_counter_helper.get_counter_dict(
                    cache_config=self.cache_config,
                    duration=event_end - self.event_start,
                    seq_len=self._seq_len(decode_data.attn_metadata),
                    ctx_blocks=self._num_blocks(decode_data.attn_metadata),
                    batch_size_padded= \
                        decode_data.token_ids.size(0), # type: ignore
                    real_batch_size=decode_data.num_decodes,
                    prompt_batch_idx=None,
                    is_prompt=False)
                self.profiler.record_counter(self.event_start, counters)

        elif dummy_decode_input_data_across_dp is not None:
            htorch.core.mark_step()
            _, _, _, dummy_logits_device = self._execute_model_generic(dummy_decode_input_data_across_dp.token_ids,
                                                                       dummy_decode_input_data_across_dp.position_ids,
                                                                       dummy_decode_input_data_across_dp.attn_metadata,
                                                                       dummy_decode_input_data_across_dp.logits_indices,
                                                                       self.kv_caches,
                                                                       None,
                                                                       None,
                                                                       warmup_mode=warmup_mode)
            htorch.core.mark_step()

        if not self.is_last_pp_rank:
            if self._mamba_spec_decode:
                self._pp_record_mamba_spec_step(scheduler_output, num_decodes, num_reqs)
            return self._non_last_pp_rank_output(scheduler_output, warmup_mode)

        if self.use_structured_output and (logits_decode or logits_prompt):
            # Scheduler places cached before prompt: the decode rows (without
            # speculative decoding; with it, decodes were masked and sampled
            # above), then the rows of the prefill requests that sample.
            logits = torch.cat(logits_decode + logits_prompt, dim=0)
            row_req_ids = structured_decode_req_ids + list(prefill_sampled_requests)
            assert logits.shape[0] == len(row_req_ids), f"{logits.shape[0]} logits rows for {len(row_req_ids)} requests"
            self.apply_grammar_bitmask(grammar_output, logits, {req_id: (i, 1) for i, req_id in enumerate(row_req_ids)})
            # Sampling metadata in the same row order.
            sampler_output, _sampling_metadata = self._run_sampling(batch_changed, logits, row_req_ids, logits.shape[0])
            num_structured_decodes = len(structured_decode_req_ids)
            # Deal with the case of incomplete prompt
            for i in range(num_structured_decodes, logits.shape[0]):
                prefill_sampled_token_ids.append(sampler_output.sampled_token_ids[i].flatten())
            if num_structured_decodes:
                decode_sampled_token_ids.append(sampler_output.sampled_token_ids[:num_structured_decodes].flatten())
            logprobs_segments.append((row_req_ids, sampler_output.logprobs_tensors))

        if self.use_async_scheduling:
            # For async scheduling: keep tokens on HPU and avoid CPU sync
            # Concatenate decode and prefill tokens on HPU
            if self.use_async_spec_decode:
                # One row of K + 1 tokens per request, -1 after its valid ones.
                width = 1 + self.speculative_config.num_speculative_tokens
                rows = [self._as_spec_rows(tensor, num_decodes, width) for tensor in decode_sampled_token_ids]
                rows += [self._as_spec_rows(tensor, tensor.numel(), width) for tensor in prefill_sampled_token_ids]
                sampled_token_ids = torch.cat(rows) if rows else torch.empty(
                    (0, width), dtype=torch.int32, device=self.device)
            elif decode_sampled_token_ids or prefill_sampled_token_ids:
                decode_sampled_token_ids = [tensor[:num_decodes] for tensor in decode_sampled_token_ids]
                # Note: this will cause an issue with the current spec decode impl, as they are on different devices
                sampled_token_ids = torch.cat(decode_sampled_token_ids + prefill_sampled_token_ids).view(-1, 1)
            else:
                sampled_token_ids = torch.empty((0, 1), dtype=torch.int32, device=self.device)

        # Before the previous step's rows are replaced below: they tell which requests verified device drafts.
        device_draft_req_ids = (self.input_batch.prev_req_id_to_index or {}) if (
            self.use_async_spec_decode and self._async_spec_draft_token_ids is not None) else {}
        num_drafts_per_req = self._spec_decode_draft_counts(scheduler_output.scheduled_spec_decode_tokens,
                                                            self.input_batch.req_ids, num_decodes, device_draft_req_ids)

        # Copy some objects so they don't get modified after returning.
        # This is important when using async scheduling.
        req_ids_output_copy = self.input_batch.req_ids.copy()

        max_req_index = max(self.input_batch.req_id_to_index.values())
        postprocessed_sampled_token_ids: list[list[int]] = [[] for _ in range(max_req_index + 1)]
        if self.use_async_scheduling:
            self.input_batch.prev_sampled_token_ids = sampled_token_ids.flatten()
            # self.input_batch.prev_sampled_token_ids_invalid_indices
            invalid_req_indices_set = set(self.invalid_req_indices)
            self.input_batch.prev_sampled_token_ids_invalid_indices = \
                invalid_req_indices_set
            self.input_batch.prev_req_id_to_index = {
                req_id: i
                for i, req_id in enumerate(self.input_batch.req_ids) if i not in invalid_req_indices_set
            }
            if self.use_async_spec_decode:
                # What the next step needs to correct counts that assumed all
                # drafts accepted (_async_spec_shift); the next step's own
                # placeholders come with the scheduler's counts (_update_states).
                self.input_batch.prev_sampled_token_ids = sampled_token_ids
                self._async_spec_prev_num_valid = (sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1,
                                                                                                  dtype=torch.int32)
                self._async_spec_prev_resume_valid = self._async_spec_prev_num_valid
                if self._mamba_spec_decode and self.use_prefix_caching and num_decodes > 0 and not warmup_mode:
                    self._async_spec_prev_resume_valid = self._copy_mamba_spec_boundary_states_async(
                        scheduler_output, num_decodes, self._async_spec_prev_num_valid)
                self._async_spec_prev_num_drafts = np.array([
                    len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, ()))
                    for req_id in self.input_batch.req_ids
                ],
                                                            dtype=np.int32)
                prefill_sampled_token_ids_device = prefill_sampled_token_ids
            else:
                # Async scheduling: keep output_token_ids the right length with a -1
                # placeholder while the real id is still copying to CPU; spliced in
                # next step by update_async_output_token_ids. Unconditional, since
                # the list is read per-request -- the batch-wide no_penalties flag
                # only gates the repair, not the append.
                for i, req_id in enumerate(self.input_batch.req_ids):
                    if i not in invalid_req_indices_set:
                        self.requests[req_id].output_token_ids.append(-1)
            # For the output, postprocessed_sampled_token_ids will be filled during serialization
        else:
            prefill_sampled_token_ids_device = prefill_sampled_token_ids
            # From this point onward, all operations are done on CPU.
            # We already have tokens. Let's copy the data to
            # CPU as is, and then discard padded tokens.
            with self.profiler.record_event('internal', "sampler_postprocessing"):
                prefill_sampled_token_ids = [tensor.cpu() for tensor in prefill_sampled_token_ids]
                if spec_decode_num_tokens is not None:
                    decode_sampled_token_ids = [tensor.cpu() for tensor in decode_sampled_token_ids]
                else:
                    decode_sampled_token_ids = [tensor.cpu()[:num_decodes] for tensor in decode_sampled_token_ids]
                if decode_sampled_token_ids + prefill_sampled_token_ids:
                    sampled_token_ids_list = torch.cat(decode_sampled_token_ids + prefill_sampled_token_ids).tolist()
                else:
                    sampled_token_ids_list = []
                sampled_token_requests = \
                    decode_sampled_requests + prefill_sampled_requests
                max_req_index = max(self.input_batch.req_id_to_index.values())
                # NOTE(Chendi): in post-processing, spec_decode might
                # return more than 1 token during decode.
                start_idx = 0
                for i, req_id in enumerate(sampled_token_requests):
                    num_tokens = spec_decode_num_tokens[
                        i] if spec_decode_num_tokens is not None and i < num_decodes else 1
                    postprocessed_sampled_token_ids[
                        self.input_batch.req_id_to_index[req_id]] += sampled_token_ids_list[start_idx:start_idx +
                                                                                            num_tokens]
                    start_idx += num_tokens

        ################## RETURN ##################

        ######### UPDATE REQUEST STATE WITH GENERATED TOKENS #########
        for req_id in self.input_batch.req_ids[:num_reqs]:
            req_state = self.requests[req_id]
            i = self.input_batch.req_id_to_index[req_id]
            # Cannot use num_computed_tokens + num_scheduled_tokens here
            # as it may include rejected spec decode tokens
            seq_len = self.input_batch.num_tokens_no_spec[i]
            token_ids = postprocessed_sampled_token_ids[i]
            num_tokens = len(token_ids)
            self.input_batch.token_ids_cpu[i, seq_len:seq_len + num_tokens] = token_ids
            self.input_batch.num_tokens[i] += len(token_ids)
            if self._mamba_spec_decode and not self.use_async_spec_decode:
                # Query positions of this step that turned out valid: the
                # accepted drafts plus the bonus token. Prefill chunks always
                # leave their state in slot 0. Decodes come first in the batch.
                # (Async scheduling: see _async_spec_accepted_recorder.)
                self._mamba_num_accepted[req_id] = max(num_tokens, 1) if i < num_decodes else 1
                if i >= num_decodes:
                    # Prefix caching: the next decode resumes from the column
                    # of the chunk's last token (see _mamba_spec_window_cols).
                    self._mamba_state_col.pop(req_id, None)
            elif self._mamba_spec_decode and i >= num_decodes:
                # The same with async scheduling, whose decodes' counts come
                # with the async output (_async_spec_accepted_recorder).
                self._mamba_state_col.pop(req_id, None)
        # Async scheduling copied them on the device after sampling.
        if (self._mamba_spec_decode and self.use_prefix_caching and num_decodes > 0 and not warmup_mode
                and not self.use_async_spec_decode):
            self._copy_mamba_spec_boundary_states(scheduler_output, num_decodes)

        # NOTE(chendi): enable cache based on PR(#20291)
        # Cache the sampled tokens in the model runner, so that the scheduler
        # doesn't need to send them back.
        # NOTE(woosuk): As an exception, when using PP, the scheduler sends
        # the sampled tokens back, because there's no direct communication
        # between the first-stage worker and the last-stage worker.
        for req_idx, sampled_ids in enumerate(postprocessed_sampled_token_ids[:num_reqs]):
            if not sampled_ids:
                continue

            start_idx = self.input_batch.num_tokens_no_spec[req_idx]
            end_idx = start_idx + len(sampled_ids)
            # NOTE(adobrzyn): assert for full max prompt length including
            # max_model_len and one token that's going to be generated
            # especially needed for biggest prompt in warm-up phase
            full_max_prompt = self.max_model_len + 1
            assert end_idx <= full_max_prompt, ("Sampled token IDs exceed the max model length. "
                                                f"Total number of tokens: {end_idx} > max_model_len: "
                                                f"{full_max_prompt}")

            self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = sampled_ids
            self.input_batch.num_tokens_no_spec[req_idx] = end_idx
            self.input_batch.num_tokens[req_idx] = end_idx
            req_id = self.input_batch.req_ids[req_idx]
            req_state = self.requests[req_id]
            req_state.output_token_ids.extend(sampled_ids)

        ################## Spec Decode ##################
        # Now, we will call drafter to propose draft token ids
        if self.speculative_config:
            self._record_draft_token_ids(
                self.propose_draft_token_ids(scheduler_output, postprocessed_sampled_token_ids, sampling_metadata,
                                             non_flattened_hidden_states, sample_hidden_states, aux_hidden_states,
                                             prefill_sampled_token_ids_device, decode_sampled_token_ids_device,
                                             non_flattened_hidden_states_prefills, sample_hidden_states_prefills,
                                             aux_hidden_states_prefills, num_decodes,
                                             prefill_data if num_prefills > 0 else None,
                                             decode_data if num_decodes > 0 else None))
        ################## Spec Decode end ##################

        # Create output.
        all_req_ids = pd_info.decode_req_ids + pd_info.prompt_req_ids
        # Compute prompt logprobs from prefill hidden states.
        prompt_logprobs_dict = self._get_prompt_logprobs_dict(prefill_hidden_states_for_logprobs, scheduler_output)

        # Build combined logprobs from all sampling calls.
        max_req_index = max(self.input_batch.req_id_to_index.values())
        logprobs = self._build_logprobs_output(logprobs_segments, max_req_index + 1, spec_logprobs)

        if not warmup_mode:
            self.maybe_wait_for_kv_save()
            finished_sending, finished_recving = self.get_finished_kv_transfers(scheduler_output)  # type: ignore
            invalid_block_ids = self.get_kv_load_errors()

        if self.use_async_scheduling:
            assert_output_rows(all_req_ids, len(postprocessed_sampled_token_ids), req_ids_output_copy)
            model_runner_output = ModelRunnerOutput(
                req_ids=req_ids_output_copy,
                sampled_token_ids=postprocessed_sampled_token_ids,
                logprobs=logprobs,
                prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
                pooler_output=[],
                kv_connector_output=KVConnectorOutput(
                    finished_sending=finished_sending,
                    finished_recving=finished_recving,
                    invalid_block_ids=invalid_block_ids,
                    mrope_position_deltas=self._take_mrope_position_deltas(),
                ),
                num_drafted_tokens_per_req=num_drafts_per_req,
                num_verified_tokens_per_req=num_drafts_per_req)
            async_output = AsyncHPUModelRunnerOutput(
                model_runner_output=model_runner_output,
                sampled_token_ids=sampled_token_ids,
                invalid_req_indices=self.invalid_req_indices,
                async_output_copy_stream=self.async_output_copy_stream,
                on_output=self._async_spec_accepted_recorder(self.input_batch.prev_req_id_to_index or {})
                if self.use_async_spec_decode and self._mamba_spec_decode else None,
                resume_valid=self._async_spec_prev_resume_valid
                if self.use_async_spec_decode and self._mamba_spec_decode and self.use_prefix_caching else None,
            )
            # Hand the async CPU copy + ready event to the input batch for the
            # next step's placeholder splice (see update_async_output_token_ids).
            self.input_batch.set_async_sampled_token_ids(
                async_output._sampled_token_ids_cpu,
                async_output._async_copy_ready_event,
            )
            # Kept always: a request skipped next step needs it to repair its placeholder when it returns.
            assert self.input_batch.prev_req_id_to_index is not None
            self._last_async_copy = (async_output._sampled_token_ids_cpu, async_output._async_copy_ready_event,
                                     self.input_batch.prev_req_id_to_index)
            return async_output
        assert_output_rows(all_req_ids, len(postprocessed_sampled_token_ids), self.input_batch.req_ids)
        model_runner_output = ModelRunnerOutput(
            req_ids=all_req_ids,
            sampled_token_ids=postprocessed_sampled_token_ids,
            logprobs=logprobs,
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            pooler_output=[],
            kv_connector_output=KVConnectorOutput(
                finished_sending=finished_sending,
                finished_recving=finished_recving,
                invalid_block_ids=invalid_block_ids,
                mrope_position_deltas=self._take_mrope_position_deltas(),
            ),
            num_drafted_tokens_per_req=num_drafts_per_req,
            num_verified_tokens_per_req=num_drafts_per_req)
        if has_kv_transfer_group():
            get_kv_transfer_group().clear_connector_metadata()

        return model_runner_output

    def _non_last_pp_rank_output(self, scheduler_output: "SchedulerOutput", warmup_mode: bool) -> ModelRunnerOutput:
        """The step output of a PP rank that is not the last: only its KV connector state.

        The last rank samples. The scheduler sends the sampled token ids back to this rank in the next step's
        scheduled_cached_reqs.new_token_ids, which _update_states reads. Pooling uses it too, but only without a KV
        connector (refused at startup): the pooling path binds no connector metadata.
        """
        finished_sending, finished_recving = set[str](), set[str]()
        invalid_block_ids: set[int] = set()
        if not warmup_mode:
            self.maybe_wait_for_kv_save()
            finished_sending, finished_recving = self.get_finished_kv_transfers(scheduler_output)  # type: ignore
            # This stage loads the KV cache of its own layers, so its load errors count too.
            invalid_block_ids = self.get_kv_load_errors()
        if has_kv_transfer_group():
            get_kv_transfer_group().clear_connector_metadata()
        return ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(finished_sending=finished_sending,
                              finished_recving=finished_recving,
                              invalid_block_ids=invalid_block_ids,
                              mrope_position_deltas=self._take_mrope_position_deltas()))

    @staticmethod
    def _spec_decode_draft_counts(scheduled_spec_decode_tokens: Mapping[str, list[int]], req_ids: list[str],
                                  num_decodes: int, device_draft_req_ids: Mapping[str, int]) -> Optional[list[int]]:
        """Per row of req_ids, the drafts verified with a real id, reported as drafted and verified.

        None in a step without drafts. Only decode rows verify drafts: a
        prefill row samples after its last real token. A -1 marks a slot with
        no draft (an empty ngram proposal, an async placeholder) and is always
        rejected, so it is not counted. Under async speculative decoding the
        requests in device_draft_req_ids verified the previous step's device
        drafts in every slot (_scatter_async_spec_input_ids).

        Unlike upstream, drafted is not what the drafter proposed: when the
        scheduler trims the drafts (token budget, grammar), both counts are the
        scheduled real drafts, so the acceptance rate is higher than upstream's.
        """
        if not scheduled_spec_decode_tokens:
            return None
        counts = []
        for i, req_id in enumerate(req_ids):
            draft_token_ids = scheduled_spec_decode_tokens.get(req_id, ())
            if i >= num_decodes:
                counts.append(0)
            elif req_id in device_draft_req_ids:
                counts.append(len(draft_token_ids))
            else:
                counts.append(sum(token_id != PLACEHOLDER_TOKEN_ID for token_id in draft_token_ids))
        return counts

    def _uses_mamba2_spec_decode(self) -> bool:
        """Whether decode steps verify draft tokens through Mamba2 layers."""
        if not self.speculative_config or not self.speculative_config.num_speculative_tokens:
            return False
        from vllm_gaudi.ops.hpu_mamba_mixer2 import HPUMambaMixer2
        if not any(isinstance(module, HPUMambaMixer2) for module in self.model.modules()):
            return False
        logger.info(
            "Speculative decoding on a Mamba2 hybrid: verifying up to %d draft tokens per step with one "
            "mamba state slot per speculative position%s.", self.speculative_config.num_speculative_tokens,
            ", moving along the block table with prefix caching" if self.use_prefix_caching else "")
        return True

    def _check_pp_spec_decode_recurrent_layers(self) -> None:
        """Refuse speculative decoding with pipeline parallelism on recurrent layers earlier stages cannot rewind.

        Earlier stages learn a step's accepted drafts only for Mamba2 layers without prefix caching (see
        _pp_settle_mamba_spec_steps). The platform refuses the other models at startup by model type; this checks the
        layers this stage loaded.
        """
        if (self.parallel_config.pipeline_parallel_size > 1 and self.speculative_config
                and self.num_mamba_like_layers > 0 and (not self._mamba_spec_decode or self.use_prefix_caching)):
            raise NotImplementedError("Speculative decoding with pipeline parallelism supports recurrent layers only "
                                      "if they are all Mamba2 and prefix caching is off.")

    @with_thread_limits()
    def load_model(self) -> None:
        import habana_frameworks.torch.core as htcore
        if self._is_quant_with_inc() or self.model_config.quantization == 'fp8':
            htcore.hpu_inference_set_env()
        logger.info("Starting to load model %s...", self.model_config.model)
        with HabanaMemoryProfiler() as m:  # noqa: SIM117
            # When load_config.device differs from the platform device (e.g.
            # "cpu" for INC quantization), upstream code that uses both
            # torch.set_default_device (via the model loader context manager)
            # and explicit device=current_platform.device_type creates a
            # device mismatch. Temporarily aligning device_type with the
            # load device makes both paths consistent, avoiding RuntimeError
            # in modules like DeepseekScalingRotaryEmbedding.
            load_device = self.vllm_config.load_config.device
            ctx = _override_platform_device_type(load_device) \
                if load_device and load_device != current_platform.device_type \
                else contextlib.nullcontext()
            # The shards' page cache would otherwise fill host memory and trip the bridge's host memory
            # threshold (recipe cache eviction), see hpu_weight_page_cache.
            with ctx, drop_weight_page_cache_during_load(self.model_config):
                try:
                    ensure_kimi_k3_patches(self.model_config)
                    self.model = get_model(vllm_config=self.vllm_config)
                except Exception:
                    report_kimi_patches_on_load_failure(self.model_config)
                    raise
            report_kimi_patches(self.model)
            if self.lora_config:
                self.model = self.load_lora_model(self.model, self.vllm_config, self.device)
        self.model_memory_usage = m.consumed_device_memory
        logger.info("Loading model weights took %.4f GB", self.model_memory_usage / float(2**30))
        self._mamba_spec_decode = self._uses_mamba2_spec_decode()
        self._check_pp_spec_decode_recurrent_layers()

        if self._is_quant_with_inc():
            logger.info("Preparing model with INC..")
            with HabanaMemoryProfiler() as m_inc:
                from neural_compressor.torch.quantization import (FP8Config, convert, prepare)
                config = FP8Config.from_json_file(os.getenv("QUANT_CONFIG", ""))
                disable_mark_scales_as_const = os.getenv("VLLM_DISABLE_MARK_SCALES_AS_CONST", "false") in ("1", "true")
                self._inc_preprocess()
                # Pre-stage weights on HPU with single-copy MoE expert views BEFORE
                # INC patching. Both prepare() (measure) and convert() (quantize)
                # end by calling model.to('hpu') on the whole model; if the plugin's
                # moe_op per-expert views are still stale host tensors at that point,
                # that move materializes a *second* on-device copy of every expert
                # weight and OOMs on large EP models (e.g. Llama-4 Maverick TP8/EP8,
                # ~2x per-card weights > HBM). Moving here first and rebinding the
                # moe_op views onto the on-device Parameters keeps a single copy, so
                # INC's internal move is a no-op. (Regressed by upstream PR #41184
                # moving the weights onto a RoutedExperts child, which changed the
                # .to() traversal order.)
                #
                # Restrict this pre-stage to MoE models only. Dense models have no
                # moe_op views to rebind, so the pre-stage move is pure overhead --
                # and for a large dense model (e.g. Llama-3.3-70B FP8 on 1 card) it
                # eagerly materializes the full pre-quantization weights on device
                # BEFORE convert() can shrink them, OOMing on model.to('hpu').
                # Leaving dense models on host until the post-INC move restores the
                # pre-#1590 behavior that convert() shrinks them first.
                if not is_fake_hpu() and _model_has_moe_experts(self.model):
                    self.model = self.model.to("hpu")
                    _rebind_moe_expert_weights(self.model)
                    htorch.core.mark_step()
                if config.measure:
                    assert self.parallel_config.data_parallel_size == 1, \
                        "Data parallelism is not supported during the calibration stage."
                    self.model = prepare(self.model, config)
                elif config.quantize:
                    # Break the contiguous bf16 expert parent into independent
                    # per-expert tensors so INC frees each bf16 expert as it emits
                    # the fp8 copy; otherwise the full bf16 parent stays resident
                    # (slices pin it) alongside the growing fp8 weights and OOMs.
                    if not is_fake_hpu():
                        _detach_moe_op_weights_to_independent(self.model, "hpu")
                        htorch.core.mark_step()
                    self.model = convert(self.model, config)
                else:
                    raise ValueError("Unknown quantization config mode,"
                                     "please validate quantization config file")
                self._sync_shared_moe_gates()
                if not is_fake_hpu():
                    self.model = self.model.to("hpu")
                    _rebind_moe_expert_weights(self.model)
                    _move_remaining_tensors_to_device(self.model, "hpu")
                    _dedup_moe_op_weights(self.model)
                    htorch.core.mark_step()
                if not disable_mark_scales_as_const:
                    htcore.hpu_initialize(self.model, mark_only_scales_as_const=True)
            self.inc_initialized_successfully = True
            self.model_memory_usage = m_inc.consumed_device_memory
            logger.info("Preparing model with INC took %.4f GB", self.model_memory_usage / float(2**30))
        elif not is_fake_hpu():
            self.model = self.model.to("hpu")
            # A CPU-first load leaves WNA16 per-expert views on the host; without
            # this they would stay there (no stray-tensor sweep on this path).
            _rebind_wna16_moe_expert_weights(self.model)
            htcore.mark_step()

        apply_model_specific_patches(self)
        try:
            hidden_layer_markstep_interval = int(os.getenv('VLLM_CONFIG_HIDDEN_LAYERS', '1'))
        except ValueError:
            logger.warning("Invalid VLLM_CONFIG_HIDDEN_LAYERS value, using default 1")
            hidden_layer_markstep_interval = 1
        model_config = getattr(self.model, "config", None)
        modify_model_layers(self.model,
                            get_target_layer_suffix_list(model_config.model_type if model_config is not None else None),
                            hidden_layer_markstep_interval)
        torch.hpu.synchronize()
        if self.is_pooling_model:
            self.set_causal_option(self.model)

        if not self.is_pooling_model:
            with HabanaMemoryProfiler() as m:
                self.model = _maybe_wrap_in_hpu_graph(
                    self.model,
                    vllm_config=self.vllm_config,
                )
        else:
            with HabanaMemoryProfiler() as m:
                disable_wrap = False
                if hasattr(self.model, "attn_type") and self.model.attn_type == 'decoder':
                    disable_wrap = True
                self.model = htorch.hpu.wrap_in_hpu_graph(self.model, disable_tensor_cache=True) \
                if htorch.utils.internal.is_lazy() and not disable_wrap  else self.model

        self.model_memory_usage = m.consumed_device_memory
        logger.info("Wrapping in HPUGraph took %.4f GB", self.model_memory_usage / float(2**30))

        ########### Spec Decode model ############
        if hasattr(self, "drafter"):
            with HabanaMemoryProfiler() as m:  # noqa: SIM117
                #logger.info("Loading drafter model %s...", self.vllm_config.speculative_config.draft_model_config)
                self.drafter.load_model(self.model.model)
                if self.use_aux_hidden_state_outputs:
                    if supports_eagle3(self.model.model):
                        self.model.model.set_aux_hidden_state_layers(
                            self.model.model.get_eagle3_default_aux_hidden_state_layers())
                    else:
                        raise RuntimeError("Model does not support EAGLE3 interface but "
                                           "aux_hidden_state_outputs was requested")
            self.model_memory_usage = m.consumed_device_memory
            logger.info("Loading drafter model weights took %.4f GB", self.model_memory_usage / float(2**30))
            if hasattr(self.drafter, "model"):
                self.drafter.model = self.drafter.model.to("hpu")
                # As for the target: WNA16 per-expert views must follow the
                # moved Parameters (e.g. the MoE of a w4a16 MTP head).
                _rebind_wna16_moe_expert_weights(self.drafter.model)
                torch.hpu.synchronize()
                with HabanaMemoryProfiler() as m:  # noqa: SIM117
                    self.drafter.model = _maybe_wrap_in_hpu_graph(self.drafter.model, vllm_config=self.vllm_config)
                self.model_memory_usage = m.consumed_device_memory
                logger.info("Wrapping in HPUGraph took %.4f GB", self.model_memory_usage / float(2**30))
        #############################################

        with HabanaMemoryProfiler() as m:
            self._maybe_compile(self.model)
            self._maybe_compile_drafter()
        self.model_memory_usage = m.consumed_device_memory
        logger.info("Compilation took %.4f GB", self.model_memory_usage / float(2**30))
        self.is_mm_optimized = is_mm_optimized(self.model)

    def set_causal_option(self, module):
        if isinstance(module, HPUAttentionImpl) and hasattr(module, 'attn_type'):
            self.is_causal = not (module.attn_type == AttentionType.ENCODER or module.attn_type
                                  == AttentionType.ENCODER_ONLY or module.attn_type == AttentionType.ENCODER_DECODER)
            return
        else:
            for child_name, child_module in module.named_children():
                self.set_causal_option(child_module)

    def _maybe_compile(self, *args, **kwargs):
        """Entrypoint for a torch.compilation of the model"""
        if (not is_fake_hpu() and not htorch.utils.internal.is_lazy()
                and not self.vllm_config.model_config.enforce_eager):
            # force_parameter_static_shapes = False  alows to use dynamic
            # shapes on tensors added to module via register_buffer()
            torch._dynamo.config.force_parameter_static_shapes = False
            self.compile_config = HPUCompileConfig()

            if self.compile_config.regional_compilation:
                self._compile_methods()
                self.regional_compilation_layers_list = [RMSNorm, VocabParallelEmbedding]
                self._regional_compilation(self.model)
                # Run the logits-processor stage eagerly: it reads the growing
                # output_token_ids lists, which otherwise recompile the sampler
                # every decode step once penalties are active. Needs
                # fullgraph=False (a disabled callee is unsupported under
                # fullgraph).
                Sampler.apply_logits_processors = torch.compiler.disable(  # type: ignore[method-assign]
                    Sampler.apply_logits_processors)
                self.sampler = self._compile(self.sampler, fullgraph=False)
                if self.speculative_config is not None:
                    # The rejection sampler was built with the sampler before it
                    # was compiled: give it the compiled one for the bonus
                    # tokens, and compile the draft rows' temperature, top-k and
                    # top-p the same way. warmup_sampler warms both.
                    self.rejection_sampler.sampler = self.sampler
                    hpu_rejection_sampler.compile_sampling_constraints(lambda fn: self._compile(fn, fullgraph=False))
            else:
                self.model = self._compile(self.model)

    def _maybe_compile_drafter(self):
        """Compile the drafter's decoder layers like the target's (Mamba2 hybrids).

        The MTP head of a Mamba2 hybrid (e.g. NemotronHMTP) runs the target's
        non-gated MoE, which HPU implements only in the graph lowering, so it
        cannot run eagerly. Its layers sit in an nn.ModuleDict, which
        _regional_compilation does not treat as regions.

        The embedding it shares with the target is compiled too: the drafter
        took the module before _regional_compilation wrapped the target's
        attribute, and run eagerly with TP > 1 it calls vLLM's
        torch.compile(dynamic=True) get_masked_input_and_mask. The bridge's
        first dynamic-shape graph arms its host-memory recipe eviction, which
        counts the page cache as used: once the host has cached the checkpoint
        it then drops every cached recipe on each insert, and each graph launch
        deserializes its recipe again.
        """
        if (not self._mamba_spec_decode or not hasattr(self.drafter, "model") or is_fake_hpu()
                or htorch.utils.internal.is_lazy() or self.vllm_config.model_config.enforce_eager):
            return
        drafter = self.drafter.model.model if isinstance(self.drafter.model, HpuModelAdapter) else self.drafter.model
        layers = drafter.model.layers
        for name, layer in list(layers.named_children()):
            self._compile_region(layers, name, layer)
        if isinstance(getattr(drafter.model, "embed_tokens", None), VocabParallelEmbedding):
            self._compile_region(drafter.model, "embed_tokens", drafter.model.embed_tokens)

    def _compile_methods(self):
        """
        Compile methods which are not part of the compiled model i.e. those
        which will not be compiled during model's compilation.
        """
        compiled_methods = [
            'metadata_processor.process_metadata',
            '_rotary_prepare_cos_sin',
            'compute_logits',
        ]
        for method_name in compiled_methods:
            method = getattr_nested(self.model, method_name, None)
            if method is not None:
                self._compile_region(self.model, method_name, method)

    def _regional_compilation(self, module, parent_module=None, module_name=None):
        """
        Recursively traverses a PyTorch module and compiles its regions, which
        can be one of two:
        1. Children of the nn.ModuleList
        2. Member of regional_compilation_layers_list
        """
        if isinstance(module, torch.nn.ModuleList):
            for children_name, children_module in module.named_children():
                self._compile_region(module, children_name, children_module)
        elif any(isinstance(module, layer) for layer in self.regional_compilation_layers_list):
            self._compile_region(
                parent_module,
                module_name,
                module,
            )
        else:
            for children_name, children_module in module.named_children():
                self._regional_compilation(children_module, module, children_name)

    def _compile_region(self, model, name, module):
        module = self._compile(module)
        setattr_nested(model, name, module)

    def _compile(self, module, **config_overrides):
        """Compile a module with the runner's compile config.

        Args:
            module: Module to compile.
            **config_overrides: HPUCompileConfig overrides, for compiling a
                single submodule under different settings than the model.
        """
        config = HPUCompileConfig(**config_overrides) if config_overrides else self.compile_config
        return torch.compile(module, **config.get_compile_args())

    def _use_graphs(self, attn_metadata, batch_size):
        if self.model_config.enforce_eager:
            return False
        # skip HPU graphs for long (query + context) prefills
        if attn_metadata is not None and attn_metadata.is_prompt:
            seq_len = attn_metadata.seq_len()
            num_blocks = attn_metadata.num_blocks()
            total_tokens = (batch_size * seq_len + num_blocks * attn_metadata.block_size)
            if total_tokens > self.max_cudagraph_capture_size:
                logger.debug_once(f"Skipping HPU graph capture for prompt with [bs, query, num_blocks] = "
                                  f"[{batch_size}, {seq_len}, {num_blocks}] due to total token count "
                                  f"{total_tokens} exceeding the threshold of {self.max_cudagraph_capture_size}.")
                return False
        return True

    def _get_model_layers(self):
        """Return the decoder layers from the model, handling both
        standard (model.model.layers) and multimodal
        (model.language_model.model.layers) layouts."""
        model = self.get_model()
        inner = getattr(model, 'model', None)
        if inner is None:
            inner = getattr(model, 'language_model', None)
            if inner is not None:
                inner = getattr(inner, 'model', None)
        if inner is None or not hasattr(inner, 'layers'):
            return None
        return inner.layers

    def _remove_duplicate_submodules(self):
        layers = self._get_model_layers()
        if layers is not None:
            for layer in layers:
                if not hasattr(layer, "self_attn"):
                    continue
                self_attn = layer.self_attn
                # delete attr kv_b_proj in self_attn,
                # as they have been transferred to the MLAImpl.
                if hasattr(self_attn, "mla_attn"):
                    mla_attn = self_attn.mla_attn
                    duplicate_mods = [
                        "kv_a_proj_with_mqa",
                        "q_proj",
                        "kv_b_proj",
                        "o_proj",
                        "fused_qkv_a_proj",
                        "q_b_proj",
                    ]
                    for m in duplicate_mods:
                        if hasattr(self_attn, m) and hasattr(mla_attn, m):
                            delattr(self_attn, m)
                    inner_mla_attn = getattr(mla_attn, "mla_attn", None)
                    if inner_mla_attn is not None:
                        # Keep a single canonical owner for shared MLA projections.
                        # INC builds parent maps from module references; duplicate
                        # owners can make alias paths win over the execution path.
                        canonical_mla_owner = getattr(inner_mla_attn, "impl", None)
                        if canonical_mla_owner is None:
                            canonical_mla_owner = inner_mla_attn

                        duplicate_mods = ["kv_b_proj"]
                        for m in duplicate_mods:
                            if hasattr(mla_attn, m) and hasattr(canonical_mla_owner, m):
                                delattr(mla_attn, m)
                            if (inner_mla_attn is not canonical_mla_owner and hasattr(inner_mla_attn, m)
                                    and hasattr(canonical_mla_owner, m)):
                                delattr(inner_mla_attn, m)

                # Remove duplicate gate from SharedFusedMoE.
                # Models like Qwen3MoE, DeepSeek-V2, etc. pass the
                # same gate module to SharedFusedMoE(gate=self.gate).
                # INC's generate_model_info() builds a module->parent
                # dict via named_children(); for shared modules the
                # last-seen parent wins. This causes INC to patch the
                # gate only inside SharedFusedMoE (experts._gate),
                # leaving the block-level reference (mlp.gate) as an
                # unpatched module with a corrupted fp8 weight.
                # Detaching _gate here ensures INC patches the gate
                # only at the block level. _sync_shared_moe_gates()
                # must be called after INC conversion to restore the
                # reference.
                mlp = getattr(layer, 'mlp', None) or getattr(layer, 'feed_forward', None)
                if mlp is not None:
                    block_gate = getattr(mlp, 'gate', None) or getattr(mlp, 'router', None)
                    experts = getattr(mlp, 'experts', None)
                    if block_gate is not None and experts is not None:
                        if getattr(experts, '_gate', None) is block_gate:
                            experts._gate = None
                            self._detached_moe_gates.add(id(experts))
                        # With upstream vLLM PR #35178 MoERunner is an
                        # nn.Module, so `self.runner.gate = gate` in
                        # FusedMoE.__init__ registers the shared gate
                        # as a child of runner. INC's
                        # generate_model_info() walks named_children()
                        # and the last-seen parent wins, so INC patches
                        # runner._modules['gate'] and leaves
                        # mlp._modules['gate'] pointing at a stale
                        # module whose weight Parameter has been
                        # mutated in-place to fp8. Unregister the gate
                        # from runner._modules (but keep runner.gate
                        # as a plain attribute so is_internal_router()
                        # and the runner's internal forward path keep
                        # working) so INC sees mlp as the sole parent.
                        runner = getattr(experts, 'runner', None)
                        if (runner is not None and isinstance(runner, torch.nn.Module)
                                and runner._modules.get('gate', None) is block_gate):
                            del runner._modules['gate']
                            object.__setattr__(runner, 'gate', block_gate)
                        # After upstream vLLM PR #41184, FusedMoE is a factory
                        # that returns a MoERunner directly, so `mlp.experts`
                        # *is* the MoERunner: there is no experts.runner child
                        # and the shared gate is registered straight on
                        # experts._modules['gate'] (not experts._gate). INC's
                        # generate_model_info() then sees the gate under both
                        # mlp and mlp.experts and (last-seen parent wins)
                        # patches experts.gate, leaving mlp.gate as a stale
                        # module whose weight is mutated in-place to fp8 -> the
                        # unpatched mlp.gate(hs) forward hits a bf16/fp8 shape
                        # mismatch. Detach the gate from the runner so INC
                        # patches only the block-level mlp.gate;
                        # _sync_shared_moe_gates() clears experts.gate after.
                        elif (isinstance(experts, torch.nn.Module)
                              and experts._modules.get('gate', None) is block_gate):
                            del experts._modules['gate']
                            object.__setattr__(experts, 'gate', block_gate)
                            self._detached_moe_gates.add(id(experts))

    def _sync_shared_moe_gates(self):
        """Apply SharedFusedMoE post-INC synchronization and compatibility.

        Synchronizes per-layer MoE state after INC conversion, including
        router handling and compatibility flags expected by INC wrappers.
        Detached gate tracking is used only as a cleanup aid.
        """

        def _sync_moe_kernel_flags(module: torch.nn.Module):
            moe_config = getattr(module, "moe_config", None)
            for name in (
                    "use_pplx_kernels",
                    "use_deepep_ht_kernels",
                    "use_deepep_ll_kernels",
                    "use_mori_kernels",
                    "use_fi_all2allv_kernels",
            ):
                setattr(module, name, bool(getattr(moe_config, name, False)))

        layers = self._get_model_layers()
        if layers is None:
            return
        for layer in layers:
            mlp = getattr(layer, 'mlp', None) or getattr(layer, 'feed_forward', None)
            if mlp is None:
                continue
            block_gate = getattr(mlp, 'gate', None) or getattr(mlp, 'router', None)
            experts = getattr(mlp, 'experts', None)
            if block_gate is not None and experts is not None:
                _sync_moe_kernel_flags(experts)
                orig_mod = getattr(experts, "orig_mod", None)
                if orig_mod is not None:
                    _sync_moe_kernel_flags(orig_mod)

                # Re-point the runner at the post-INC block-level gate.
                # _remove_duplicate_submodules() detached the gate from the
                # runner so INC would patch it only under mlp; the reference
                # kept there is the pre-INC module, whose weight was mutated
                # in place to fp8. The runner still owns gate application
                # (upstream removed the external-router path together with
                # is_internal_router), and models pass router_logits as a
                # placeholder equal to hidden_states, so leaving the runner
                # without a gate sends hidden_states into expert selection.
                # object.__setattr__ keeps the gate out of _modules so INC's
                # module->parent map still sees mlp as the sole parent.
                if isinstance(experts, MoERunner):
                    object.__setattr__(experts, "gate", block_gate)
                elif not isinstance(
                        getattr(type(experts), "is_internal_router", None),
                        property,
                ):
                    # INC wrappers (e.g. PatchedMixtralMoE) may inherit
                    # is_internal_router as a read-only @property.
                    experts.is_internal_router = False
                runner = getattr(experts, "runner", None)
                if runner is not None and hasattr(runner, "gate"):
                    object.__setattr__(runner, "gate", block_gate)

                if id(experts) in self._detached_moe_gates:
                    self._detached_moe_gates.remove(id(experts))

    def _inc_preprocess(self):
        _apply_inc_patch()
        self._detached_moe_gates: set[int] = set()
        self._remove_duplicate_submodules()

        # INC's PatchedMixtralMoE accesses kernel flags directly on
        # the module. Reuse the existing _sync_moe_kernel_flags logic
        # (which reads from moe_parallel_config) so all 5 flags are set
        # before INC conversion.
        def _sync_moe_kernel_flags(module: torch.nn.Module):
            moe_config = getattr(module, "moe_config", None)
            for name in (
                    "use_pplx_kernels",
                    "use_deepep_ht_kernels",
                    "use_deepep_ll_kernels",
                    "use_mori_kernels",
                    "use_fi_all2allv_kernels",
            ):
                setattr(module, name, bool(getattr(moe_config, name, False)))

        for mod in self.model.modules():
            if isinstance(mod, MoERunner):
                _sync_moe_kernel_flags(mod)

    def log_graph_warmup_summary(self, buckets, is_prompt, total_mem):
        phase = f'Graph/{"Prompt" if is_prompt else "Decode"}'
        msg = (f'{phase} captured:{len(buckets)} '
               f'used_mem:{format_bytes(total_mem)}')
        logger.info(msg)

    def log_warmup(self, phase, i, max_i, first_dim, second_dim, third_dim, causal=False):
        free_mem = format_bytes(HabanaMemoryProfiler.current_free_device_memory())
        msg = (f"[Warmup][{phase}][{i + 1}/{max_i}] "
               f"batch_size:{first_dim} "
               f"query_len:{second_dim} "
               f"num_blocks:{third_dim} "
               f"free_mem:{free_mem}")
        tqdm.write(msg)

    def log_warmup_multimodal(self, phase, i, max_i, batch_size, seq_len, w, h):
        free_mem = format_bytes(HabanaMemoryProfiler.current_free_device_memory())
        msg = (f"[Warmup][{phase}][{i+1}/{max_i}] "
               f"batch_size:{batch_size} "
               f"seq_len:{seq_len} "
               f"resolution:{w}X{h} "
               f"free_mem:{free_mem}")
        logger.info(msg)

    def warmup_sampler(self):
        """
        Warmup the sampler with different temperature, top-p, and top-k values.
        """
        # Choose batch sizes for warmup based on bucketing
        # Note: We skip batch_size=0 because you can't sample from empty logits
        decode_buckets = self.bucketing_manager.decode_buckets
        if self._mamba_spec_decode:
            # Spec decode buckets count token rows (bs * (K + 1)), while the
            # sampler takes one row per request, and Mamba2 hybrids keep the
            # input batch at max_num_seqs.
            decode_buckets = self.bucketing_manager.seed_decode_buckets
        test_batch_sizes = list(dict.fromkeys([1] + [bucket[0] for bucket in decode_buckets if bucket[0] > 0]))

        # Test different sampling configurations
        sampling_configs = [
            # (temperature, top_p, top_k, batch_changed)
            (0.0, 1.0, 0, True),  # Greedy sampling
            (1.0, 1.0, 0, True),  # Random sampling with temp=1.0
            (0.7, 0.9, 50, True),  # Common creative settings
            (0.3, 0.95, 20, True),  # Conservative settings
            (1.2, 0.8, 100, True),  # High temperature settings
            (0.8, 0.85, 0, True),  # Different top-p sampling
            (0.0, 1.0, 0, False),  # Greedy sampling
            (1.0, 1.0, 0, False),  # Random sampling with temp=1.0
            (0.7, 0.9, 50, False),  # Common creative settings
            (0.3, 0.95, 20, False),  # Conservative settings
            (1.2, 0.8, 100, False),  # High temperature settings
            (0.8, 0.85, 0, False),  # Different top-p sampling
        ]

        logger.info("Warming up sampler with batch sizes: %s and following configs:", test_batch_sizes)
        for temp, top_p, top_k, batch_changed in sampling_configs:
            logger.info("temp=%s, top_p=%s, top_k=%s, batch_changed=%s", temp, top_p, top_k, batch_changed)
        logger.info("Starting sampler warmup...")

        for batch_size in test_batch_sizes:
            dummy_hidden_states = torch.randn(batch_size, self.hidden_size, dtype=self.dtype, device=self.device)
            if self.lora_config:
                lora_logits_mask = torch.zeros(batch_size,
                                               (self.lora_config.max_loras) * self.lora_config.max_lora_rank,
                                               dtype=self.lora_config.lora_dtype).to('hpu')
                LoraMask.setLoraMask(lora_logits_mask)

            # Create dummy requests for this specific configuration
            dummy_req_ids = [f"warmup_req_{batch_size}_{i}" for i in range(batch_size)]

            # Get TP-rank specific vocab range to use correct token IDs during warmup
            # This ensures each TP rank compiles with tokens in its vocab range,
            # matching runtime behavior.
            tp_rank = get_tensor_model_parallel_rank()
            tp_size = get_tensor_model_parallel_world_size()
            vocab_size = self.input_batch.vocab_size
            per_partition_vocab_size = vocab_size // tp_size
            vocab_start = tp_rank * per_partition_vocab_size
            # Use token IDs from this TP rank's vocab range
            dummy_prompt_tokens = list(range(vocab_start, vocab_start + min(10, per_partition_vocab_size)))

            for i, req_id in enumerate(dummy_req_ids):
                self.requests[req_id] = CachedRequestState(
                    req_id=req_id,
                    prompt_token_ids=dummy_prompt_tokens,  # TP-rank specific tokens
                    mm_features=[],
                    sampling_params=SamplingParams(),
                    pooling_params=None,
                    generator=None,
                    block_ids=[[0]],
                    num_computed_tokens=10,
                    output_token_ids=[],
                )
                self.input_batch.req_id_to_index[req_id] = i

            if not self.is_pooling_model:
                dummy_logits = self.model.compute_logits(dummy_hidden_states)
                for temp, top_p, top_k, batch_changed in sampling_configs:
                    # Clear previous sampling state
                    self.input_batch.top_p_reqs = set()
                    self.input_batch.top_k_reqs = set()

                    for i, req_id in enumerate(dummy_req_ids):
                        self.requests[req_id].sampling_params = SamplingParams(
                            temperature=temp,
                            top_p=top_p,
                            top_k=top_k,
                        )

                        if temp == 0.0:  # Greedy sampling
                            self.input_batch.greedy_reqs.add(req_id)
                        else:  # Random sampling
                            self.input_batch.random_reqs.add(req_id)

                        # IMPORTANT: Also update top_p_reqs and top_k_reqs
                        # to ensure correct sampling path is taken
                        if top_p < 1.0:
                            self.input_batch.top_p_reqs.add(req_id)
                            self.input_batch.top_p_cpu[i] = top_p
                        if 0 < top_k < self.input_batch.vocab_size:
                            self.input_batch.top_k_reqs.add(req_id)
                            self.input_batch.top_k_cpu[i] = top_k
                        else:
                            self.input_batch.top_k_cpu[i] = self.input_batch.vocab_size

                    self.input_batch.req_output_token_ids = [
                        item[1] for item in self._generate_req_id_output_token_ids_lst(dummy_req_ids, pad_to=batch_size)
                    ]
                    self.input_batch.refresh_sampling_metadata()

                    _sampler_output, _sampling_metadata = self._run_sampling(batch_changed=batch_changed,
                                                                             logits_device=dummy_logits,
                                                                             request_ids=dummy_req_ids,
                                                                             pad_to=dummy_logits.shape[0])
                    if self.speculative_config is not None:
                        # The draft rows' sampling constraints: one row per
                        # request with one draft token, as float32 logits.
                        hpu_rejection_sampler.warmup_sampling_constraints(dummy_logits.float(), _sampling_metadata)

                    # Cleanup after sampling
                    self.input_batch.greedy_reqs = set()
                    self.input_batch.random_reqs = set()
                    self.input_batch.req_output_token_ids = []

            # Cleanup after batch has been warmed up
            self.input_batch.req_id_to_index = {}
            self.input_batch.top_p_reqs = set()
            self.input_batch.top_k_reqs = set()
            self.requests = {}

        # Final synchronization to ensure all operations are completed
        torch.hpu.synchronize()

        logger.info("Sampler warmup completed successfully")

    def warmup_graphs(self, buckets, is_prompt, kv_caches, starting_mem=0, total_batch_seq=0.001):
        total_mem = starting_mem
        idx = 0
        num_candidates = len(buckets)
        captured_all = True
        developer_settings = get_config().VLLM_DEVELOPER_MODE
        phase = 'Prompt' if is_prompt else 'Decode'
        desc = f'{phase} warmup processing: '
        with tqdm(total=num_candidates, desc=desc, unit="item") as pbar:
            for idx, (batch_size, seq_len, num_blocks) in enumerate(reversed(buckets)):
                if seq_len > self.max_num_tokens:
                    continue
                # Graph memory usage is proportional to seq dimension in a batch
                if is_prompt:
                    batch_seq = batch_size * seq_len * num_blocks if num_blocks else batch_size * seq_len
                else:
                    batch_seq = batch_size

                graphed_bucket = (batch_size, seq_len, num_blocks, is_prompt)
                if graphed_bucket in self.graphed_buckets:
                    continue
                self.graphed_buckets.add(graphed_bucket)
                if developer_settings:
                    self.log_warmup(phase, idx, num_candidates, batch_size, seq_len, num_blocks)
                prompt_cfg, decode_cfg = None, None
                with HabanaMemoryProfiler() as mem_prof:
                    if is_prompt:
                        prompt_cfg = (batch_size, seq_len, num_blocks)
                    else:
                        decode_cfg = (batch_size, 1, num_blocks)
                    if decode_cfg and self._mamba_spec_decode:
                        self._warmup_mamba_spec_decode_bucket(decode_cfg)
                    else:
                        self._prepare_dummy_scenario(prompt_cfg, decode_cfg)
                    if not is_prompt:
                        for longest in self._dsa_warmup_req_blocks(batch_size, num_blocks, self.attn_block_size):
                            self._prepare_dummy_scenario(None, decode_cfg, decode_longest_blocks=longest)
                # TODO(kzawora): align_workers
                used_mem = mem_prof.consumed_device_memory
                total_mem += used_mem
                total_batch_seq += batch_seq

                pbar.set_postfix_str(f"{idx}/{num_candidates}")
                pbar.update(1)

        return total_mem, total_batch_seq, captured_all

    def _add_dummy_request(self,
                           requests,
                           num_scheduled_tokens,
                           num_computed_tokens,
                           total_tokens,
                           scheduled_tokens,
                           is_prompt,
                           block_id=0):
        # Spec decode: blocks should include look ahead tokens (eagle)
        total_tokens_for_blocks = total_tokens
        if self.speculative_config and uses_eagle_proposer(self.speculative_config):
            # Consider the block space for draft tokens to propose
            total_tokens_for_blocks += self.speculative_config.num_speculative_tokens
            # Check the limit of the max model length
            if total_tokens_for_blocks > self.max_model_len:
                total_tokens_for_blocks = self.max_model_len

        prompt_token_ids = list(range(total_tokens))
        num_blocks = round_up(total_tokens_for_blocks, self.block_size) // self.block_size

        req_id = f'{len(requests)}'
        # With speculative decoding, Mamba2 groups get one extra state block per
        # speculative token, as the scheduler allocates them.
        block_ids = [[block_id] * (round_up(total_tokens_for_blocks, g.block_size) // g.block_size +
                                   (g.manager_config.params.num_speculative_blocks if
                                    (self._mamba_spec_decode and is_mamba_group(g)) else 0))
                     for g in self.kv_cache_config.kv_cache_groups] if self.num_mamba_like_layers > 0 else [[block_id] *
                                                                                                            num_blocks]
        if self.is_pooling_model:
            model = cast(VllmModelForPooling, self.get_model())
            supported_tasks = self.get_supported_pooling_tasks()
            # Prefer the embed/classify request tasks; sorting keeps the fallback identical across workers.
            task = next(t for t in ("embed", "classify", *sorted(supported_tasks)) if t in supported_tasks)
            pooling_param = PoolingParams(task=task)
            to_update = model.pooler.get_pooling_updates(pooling_param.task)
            to_update.apply(pooling_param)

            req = NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt_token_ids,
                mm_features=[],
                sampling_params=None,
                pooling_params=pooling_param,
                block_ids=block_ids,
                num_computed_tokens=num_computed_tokens,
                lora_request=None,
                prefill_token_ids=prompt_token_ids,
            )
        else:
            sampling_params = SamplingParams(temperature=0.0)

            req = NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt_token_ids,
                mm_features=[],
                sampling_params=sampling_params,
                pooling_params=None,
                block_ids=block_ids,
                num_computed_tokens=num_computed_tokens,
                lora_request=None,
                prefill_token_ids=prompt_token_ids,
            )
        requests.append(req)
        if is_prompt:
            num_scheduled_tokens[req_id] = len(prompt_token_ids) - num_computed_tokens
        else:
            num_scheduled_tokens[req_id] = scheduled_tokens

    def _dsa_index_width(self, num_rows, num_blocks, max_req_blocks, block_size):
        """Static per-request block width for the DSA decode indexer, or None to rank over all blocks.

        Widths grow x4 from the smallest one holding index_topk slots, bounding both padding waste
        and the number of graph variants per decode bucket.
        """
        if self.dsa_index_topk is None or num_rows <= 1:
            return None
        width = cdiv(self.dsa_index_topk, block_size)
        while width < max_req_blocks:
            width *= 4
        return width if width < num_blocks else None

    def _dsa_warmup_req_blocks(self, batch_size, num_blocks, block_size):
        """Longest-request block counts that make warmup hit every DSA index width of a decode bucket."""
        if self.dsa_index_topk is None or batch_size <= 1 or self.speculative_config:
            return []
        # The default warmup scenario: one block per request for contiguous PA, else an even split.
        default_longest = 1 if self.use_contiguous_pa else cdiv(num_blocks, batch_size)
        natural = self._dsa_index_width(batch_size, num_blocks, default_longest, block_size)
        longest_cap = min(cdiv(self.max_model_len, block_size),
                          num_blocks if self.use_contiguous_pa else num_blocks - (batch_size - 1))
        req_blocks = []
        width = cdiv(self.dsa_index_topk, block_size)
        while True:
            # One block past the largest width below num_blocks takes the batch-wide (None) path.
            target = width if width < num_blocks else None
            longest = min(width if target is not None else width // 4 + 1, longest_cap)
            if target != natural and self._dsa_index_width(batch_size, num_blocks, longest, block_size) == target:
                req_blocks.append(longest)
            if target is None:
                return req_blocks
            width *= 4

    def _build_dsa_block_index(self, block_tables, num_rows, num_blocks, width):
        index = np.full((num_rows, width), num_blocks, dtype=np.int32)
        offset = 0
        for row, table in enumerate(block_tables):
            # Contiguous PA lays block_list out by block id; otherwise it is the flattened tables.
            index[row, :len(table)] = table if self.use_contiguous_pa else range(offset, offset + len(table))
            offset += len(table)
        return torch.from_numpy(index)

    def _generate_seq_lengths(self, num_samples, num_blocks, block_size):
        # For contiguous PA, cap num_blocks to physical KV cache size because
        # block_id = num_blocks - 1 must be a valid physical block.
        # For non-contiguous PA, block_id=0 is always valid and runtime can
        # exceed physical blocks via prefix-sharing, so don't cap.
        if self.use_contiguous_pa:
            num_blocks = min(self.kv_cache_config.num_blocks, num_blocks)

        assert num_samples <= num_blocks
        blocks = [num_blocks // num_samples] * num_samples
        missing_blocks = num_blocks - sum(blocks)
        for i in range(missing_blocks):
            blocks[i] += 1

        # Leave space for the output token and draft tokens to propose
        num_lookahead_tokens = 1
        if self.speculative_config and uses_eagle_proposer(self.speculative_config):
            # Consider the token space for draft tokens to propose
            # The draft tokens for eagle consumes block table space
            num_lookahead_tokens += self.speculative_config.num_speculative_tokens
        seq_lengths = [
            min(b * block_size - num_lookahead_tokens, self.max_model_len - num_lookahead_tokens) for b in blocks
        ]
        return seq_lengths

    def distribute_sum_evenly(self, total_sum, max_length):
        '''
        Return a balanced list of ints that sums up to total_sum.
        List cannot be longer than max_length.
        '''
        base, remain = divmod(total_sum, max_length)
        result = [base] * max_length

        for i in range(remain):
            result[i] += 1

        return result

    def get_merged_prefill_seq_lens(self, query_len, ctx_blocks):
        '''
        Get seperate sequence lengths from merged layout to individual
        samples.
        Returns list of sequence length (including query and context) and
        context lengths.
        '''
        ctx_list = self.distribute_sum_evenly(ctx_blocks, self.max_num_seqs)
        query_list = self.distribute_sum_evenly(query_len, self.max_num_seqs)
        prompt_list = [q + c * self.block_size for q, c in zip(query_list, ctx_list)]
        ctx_list = ctx_list if len(ctx_list) > 0 else [0] * len(prompt_list)
        return prompt_list, ctx_list

    def _prepare_dummy_scenario(self, prompt_cfg, decode_cfg, decode_longest_blocks=None, decode_num_tokens=1):
        """Run one dummy step. decode_num_tokens > 1 gives every decode request
        decode_num_tokens - 1 draft tokens (speculative decode verification)."""
        requests: list[NewRequestData] = []
        scheduled_tokens: dict[str, int] = {}
        spec_decode_tokens: dict[str, list[int]] = {}

        if prompt_cfg:
            prompt_bs, prompt_query_len, prompt_num_blocks = prompt_cfg

            if self.is_pooling_model:
                prompt_total_tokens = [prompt_query_len]
                prompt_num_context_blocks = [0]
            else:
                prompt_ctx_len = prompt_num_blocks * self.block_size
                prompt_total_tokens = [prompt_query_len + prompt_ctx_len]
                prompt_num_context_blocks = [prompt_num_blocks]
                if self.max_model_len < sum(prompt_total_tokens):
                    if self.use_merged_prefill:
                        # split query and ctx in merged prefill case
                        prompt_total_tokens, prompt_num_context_blocks = \
                             self.get_merged_prefill_seq_lens(prompt_query_len,
                                                         prompt_num_blocks)
                    else:
                        # With chunked prefill, query bucket + ctx * block_size
                        # can exceed max_model_len when the bucket pads beyond
                        # the actual last chunk size. Recompute context blocks
                        # so that ctx * block_size + query_len <= max_model_len
                        # and scheduled tokens == prompt_query_len exactly.
                        capped_ctx = max(0, (self.max_model_len - prompt_query_len) // self.block_size)
                        prompt_num_context_blocks = [capped_ctx]
                        prompt_total_tokens = [capped_ctx * self.block_size + prompt_query_len]
            for _ in range(prompt_bs):
                for tokens, context_len in zip(prompt_total_tokens, prompt_num_context_blocks):
                    if self.speculative_config and uses_eagle_proposer(self.speculative_config):
                        # Leave the block space for draft tokens to propose
                        # The draft tokens for eagle consumes block table space
                        num_speculative_tokens = self.speculative_config.num_speculative_tokens
                        tokens -= num_speculative_tokens
                        prompt_query_len -= num_speculative_tokens
                    self._add_dummy_request(requests,
                                            scheduled_tokens,
                                            num_computed_tokens=(context_len * self.block_size),
                                            total_tokens=tokens,
                                            scheduled_tokens=prompt_query_len,
                                            is_prompt=True)
        if decode_cfg:
            decode_bs, decode_query_len, decode_num_blocks = decode_cfg
            # Use attn_block_size (the actual kernel block granularity used in
            # _create_decode_input_data) rather than block_size (the KV-manager
            # page size).  For hybrid models these differ after
            # initialize_kv_cache aligns attn page size to mamba page size,
            # causing warmup to record wrong num_blocks otherwise.
            decode_block_size = self.attn_block_size
            if self.use_contiguous_pa:
                # For sliding window models, each dummy sequence needs at least
                # sliding_block_size blocks to properly warmup the window_block_list
                # bucket sizes. With force_non_contiguous=True, the bucket is based
                # on len(block_list) not max(block_list)+1, so we need enough blocks
                # per sequence to match runtime window sizes.
                if self.interleaved_sliding_window:
                    sw_blocks = self.sliding_window // decode_block_size + 1
                    min_tokens_per_seq = sw_blocks * decode_block_size
                else:
                    min_tokens_per_seq = decode_block_size
                # Contiguous PA buckets by the highest kernel block id + 1, so
                # place the dummy blocks to make that id bucket - 1, capped at
                # the physical pool. Under virtual block splitting scheduler
                # block s holds kernel blocks s * ratio .. s * ratio + ratio - 1.
                block_id, min_tokens_per_seq = contiguous_dummy_decode_layout(decode_num_blocks, self._num_attn_blocks,
                                                                              self.kv_cache_config.num_blocks,
                                                                              decode_block_size, min_tokens_per_seq,
                                                                              self.interleaved_sliding_window)
                decode_seq_lengths = [min_tokens_per_seq] * decode_bs
                if decode_longest_blocks:
                    decode_seq_lengths[0] = min(decode_longest_blocks * decode_block_size, self.max_model_len) - 1
            else:
                if decode_longest_blocks:
                    # DSA warmup only; _dsa_warmup_req_blocks yields nothing under speculative decoding.
                    assert decode_num_tokens == 1
                    other_blocks = min(decode_num_blocks - decode_longest_blocks,
                                       (decode_bs - 1) * decode_longest_blocks)
                    decode_seq_lengths = [min(decode_longest_blocks * decode_block_size, self.max_model_len) - 1] + \
                        (self._generate_seq_lengths(decode_bs - 1, other_blocks,
                                                    decode_block_size) if decode_bs > 1 else [])
                else:
                    # Every decode token gets its own block-table row, so with
                    # decode_num_tokens tokens each request takes that share.
                    decode_seq_lengths = self._generate_seq_lengths(decode_bs, decode_num_blocks // decode_num_tokens,
                                                                    decode_block_size)
                block_id = 0

            # A step schedules at most max_num_tokens tokens. If drafts for every
            # request would exceed that, the scheduler gives them to fewer
            # requests: so does the dummy step, whose padded shape still has
            # decode_num_tokens tokens per request.
            num_with_drafts = len(decode_seq_lengths)
            if decode_num_tokens > 1:
                num_with_drafts = min(num_with_drafts,
                                      (self.max_num_tokens - len(decode_seq_lengths)) // (decode_num_tokens - 1))
            for k, dsl in enumerate(decode_seq_lengths):
                num_request_tokens = decode_num_tokens if k < num_with_drafts else 1
                if num_request_tokens > 1:
                    # The drafts follow the request's tokens and must stay within max_model_len, as a real request's
                    # do. _generate_seq_lengths leaves room for them only for EAGLE-style drafters.
                    dsl = min(dsl, self.max_model_len - num_request_tokens)
                self._add_dummy_request(requests,
                                        scheduled_tokens,
                                        num_computed_tokens=dsl,
                                        total_tokens=dsl,
                                        scheduled_tokens=num_request_tokens,
                                        is_prompt=False,
                                        block_id=block_id)
                if num_request_tokens > 1:
                    spec_decode_tokens[requests[-1].req_id] = [0] * (num_request_tokens - 1)
        self._execute_dummy_scenario(requests, scheduled_tokens, spec_decode_tokens)

    def _warmup_mamba_spec_decode_bucket(self, decode_cfg):
        """Decode warmup of a Mamba2 hybrid with speculative decoding.

        Spec decode buckets are (bs * T, 1, blocks) token rows, which the plain
        decode warmup runs as bs * T one-token requests. That fits attention,
        whose rows are independent, but the mamba layers see bs requests of T
        tokens each, and the input batch only holds max_num_seqs requests. Warm
        the shapes the runtime uses instead: the batch size as one-token
        requests if it is a seed bucket (steps without drafts), and bs requests
        of T tokens if it is a seed bucket times T. The latter needs room for a
        draft within max_num_tokens, else a step cannot have that shape.
        """
        batch_size, _, num_blocks = decode_cfg
        num_tokens = 1 + self.speculative_config.num_speculative_tokens
        seed_batch_sizes = {bucket[0] for bucket in self.bucketing_manager.seed_decode_buckets}
        if batch_size in seed_batch_sizes:
            self._prepare_dummy_scenario(None, decode_cfg)
        spec_batch_size = batch_size // num_tokens
        if (batch_size % num_tokens == 0 and spec_batch_size in seed_batch_sizes
                and spec_batch_size < self.max_num_tokens
                and (self.use_contiguous_pa or num_blocks // num_tokens >= spec_batch_size)):
            self._prepare_dummy_scenario(None, (spec_batch_size, 1, num_blocks), decode_num_tokens=num_tokens)

    def _execute_dummy_scenario(self, requests, scheduled_tokens, spec_decode_tokens=None):
        from vllm.v1.core.sched.output import (SchedulerOutput, CachedRequestData)

        sched_output = SchedulerOutput(
            scheduled_new_reqs=requests,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=scheduled_tokens,
            total_num_scheduled_tokens=sum(scheduled_tokens.values()),
            scheduled_spec_decode_tokens=spec_decode_tokens or {},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
        )
        cleanup = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(req.req_id for req in requests),
            free_encoder_mm_hashes=[],
        )
        try:
            self.execute_model(sched_output, warmup_mode=True)
            self.sample_tokens(None)
        except Exception:
            # The engine keeps serving after a failed /health_generate probe (HPUWorker.probe_forward), so do not
            # leave the dummy requests (and their mamba slots) in the runner. Best effort: re-raise the step's error.
            try:
                self.execute_model(cleanup, warmup_mode=True)
            except Exception:
                logger.warning("Cleanup after a failed dummy step failed", exc_info=True)
            raise
        self.execute_model(cleanup, warmup_mode=True)

    def _generate_profiling(self, prompt_cfg, decode_cfg):
        steps = 3
        profiler = setup_profiler(warmup=steps - 1, active=1)
        if prompt_cfg and prompt_cfg not in self.bucketing_manager.prompt_buckets:
            self.bucketing_manager.prompt_buckets.insert(0, prompt_cfg)
        elif decode_cfg and decode_cfg not in self.bucketing_manager.decode_buckets:
            self.bucketing_manager.decode_buckets.insert(0, decode_cfg)
        torch.hpu.synchronize()
        profiler.start()
        for _ in range(steps):
            self._prepare_dummy_scenario(prompt_cfg, decode_cfg)
            torch.hpu.synchronize()
            profiler.step()
        profiler.stop()

    @staticmethod
    def _parse_profile_cfg(profile_cfg):
        if profile_cfg:
            return tuple(map(int, profile_cfg.split(',')))
        return None

    @staticmethod
    def _parse_legacy_profile_cfg(profile_cfg):
        if profile_cfg:
            cfg = profile_cfg.split('_')
            assert cfg[0] in ['prompt', 'decode']
            return (cfg[0], int(cfg[1]), int(cfg[2]), cfg[3] == 't')
        return None

    def _read_profiling_cfg(self):
        prompt_cfg = self._parse_profile_cfg(os.environ.get('VLLM_PROFILE_PROMPT', None))
        decode_cfg = self._parse_profile_cfg(os.environ.get('VLLM_PROFILE_DECODE', None))
        legacy_cfg = self._parse_legacy_profile_cfg(os.environ.get('VLLM_PT_PROFILE', None))
        if legacy_cfg and not (prompt_cfg or decode_cfg):
            phase, bs, seq_or_blocks, use_graphs = legacy_cfg
            assert use_graphs != self.model_config.enforce_eager, \
                "'use_graphs' is out of sync with model config. " \
                "Either change the flag or change vllm engine parameters"
            if phase == 'prompt':
                prompt_cfg = (bs, seq_or_blocks, 0)
            else:
                decode_cfg = (bs, seq_or_blocks)
        # align with current bucketing
        if decode_cfg:
            decode_cfg = (decode_cfg[0], 1, decode_cfg[1])
        return prompt_cfg, decode_cfg

    def get_patch_size_from_model(self):
        """Get patch_size from the loaded vision model.

        Different vision models expose the tower at different attribute names
        and nesting depths, so probe the known layouts:
          * Qwen2.5-VL and similar: ``model.model.visual.patch_size``
          * Kimi-K2.5/K2.6 (MoonViT): ``vision_tower.patch_size``
        Falls back to 1 only when no known vision tower is found.
        """
        model = self.get_model()
        candidates = [
            getattr(getattr(model, 'model', None), 'visual', None),
            getattr(model, 'visual', None),
            getattr(model, 'vision_tower', None),
        ]
        for vision_model in candidates:
            patch_size = getattr(vision_model, 'patch_size', None)
            if patch_size is not None:
                # Some towers store patch_size as a (h, w) tuple/list.
                if isinstance(patch_size, (tuple, list)):
                    return int(patch_size[0])
                return int(patch_size)
        return 1

    def _get_dummy_mm_inputs_with_options(
        self,
        modality: str,
        count: int,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        cap_video: bool = False,
    ):
        """Helper to get dummy multimodal inputs with custom options.

        A video with width, height and num_frames set is built at exactly that shape unless cap_video is True, which
        keeps the upstream builder capping each axis to the model's maximum.
        """

        # Modalities whose items are single still images at a raw WxH and can
        # therefore be warmed through the raw-image path below. 'image' is the
        # generic case; 'vision_chunk' is Kimi-K2.5/K2.6's unified image/video
        # modality, whose image items are still PIL images (wrapped in a
        # VisionChunkImage dict) that resize per-resolution in the tower.
        image_like_modalities = ('image', 'vision_chunk')

        # Create custom mm_options with specific width/height
        mm_options = None
        if width is not None and height is not None:
            if modality in image_like_modalities:
                # Keyed as "image" to select the raw path. The raw branch passes
                # it to get_dummy_inputs only for the prompt; the dummy items it
                # builds are replaced by the raw images, so the key/modality
                # mismatch for vision_chunk does not matter.
                mm_options = {"image": ImageDummyOptions(count=count, width=width, height=height)}
            elif modality == 'video':
                mm_options = {
                    "video":
                    VideoDummyOptions(count=count,
                                      width=width,
                                      height=height,
                                      num_frames=num_frames if num_frames is not None else 100)
                }
            else:
                logger.warning("Unsupported modality '%s' for custom mm_options, "
                               "falling back to default options.", modality)

        # Use the registry's API with custom mm_options
        if mm_options is not None:
            processor = self._get_mm_warmup_processor()
            if modality in image_like_modalities:
                # Build the dummy image at the requested raw WxH directly and
                # run it through the model's own processor. The upstream
                # DummyInputsBuilder._get_dummy_images clamps width/height
                # independently against the model's max-feature size, which
                # distorts the aspect ratio (e.g. 1770x1180 -> 1120x1180 ->
                # wrong grid) so the warmed grid no longer matches what a real
                # image of that resolution produces at serving time. Feeding a
                # raw image straight through processor.apply lets the model's
                # resize (smart_resize / navit_resize / ...) pick the exact
                # same grid as real traffic, guaranteeing a warmup cache hit.
                processor_inputs = self._build_raw_image_processor_inputs(processor, modality, count, width, height,
                                                                          mm_options)
            elif modality == 'video' and num_frames is not None and not cap_video:
                # Upstream get_dummy_inputs caps width, height and num_frames independently against the model's
                # largest size and max_model_len, so the warmed grid can differ from a real video of this shape.
                processor_inputs = self._build_raw_video_processor_inputs(processor, count, width, height, num_frames,
                                                                          mm_options)
            else:
                # vllm#57967 moved get_dummy_processor_inputs from the dummy builder onto the processor.
                processor_inputs = processor.get_dummy_inputs(
                    seq_len=self.model_config_copy.max_model_len,
                    mm_counts={modality: count},
                    mm_options=mm_options,
                )
            from vllm.multimodal.processing import TimingContext
            from vllm.multimodal.processing.context import profiling_media

            # Dummy media, not a request: keep it out of the per-prompt media byte limits (vllm#69098), as
            # upstream's own get_dummy_mm_inputs does.
            with profiling_media():
                dummy_mm_inputs = processor.apply(processor_inputs, timing_ctx=TimingContext(enabled=False))
        else:
            # Fallback to default options. vllm#57674 moved get_dummy_mm_inputs
            # from MultiModalRegistry onto the processor.
            dummy_mm_inputs = self._get_mm_warmup_processor().get_dummy_mm_inputs(mm_counts={modality: count})

        return dummy_mm_inputs

    def _build_raw_image_processor_inputs(self, processor, modality, count, width, height, mm_options=None):
        """Build ProcessorInputs from raw WxH images, bypassing the upstream
        per-dimension clamp in DummyInputsBuilder._get_dummy_images.

        Takes the prompt of processor.get_dummy_inputs (called with mm_options,
        as the capped path would be) but supplies our own solid image at the
        requested raw WxH. The upstream builder clamps width and height *independently*
        against the model's max-feature size, distorting the aspect ratio so
        the warmed grid stops matching real traffic. Feeding the raw image
        straight through processor.apply lets the model's own resize
        (smart_resize / navit_resize / ...) pick exactly the same grid it
        would for a real image of that resolution -- including scaling an
        oversized image down -- so warmup and serving grids are identical by
        construction.
        """
        from PIL import Image

        def build_mm_items():
            images = [Image.new("RGB", (width, height), color=255)] * count
            # vision_chunk (Kimi-K2.5/K2.6) does not accept bare PIL images: its
            # parser expects VisionChunkImage dicts ({"type": "image", "image":
            # PIL}). 'image' takes the raw PIL directly. Wrap accordingly so the
            # raw WxH still flows through the model's own resize (navit_resize) and
            # the warmed grid matches real serving traffic.
            return [{"type": "image", "image": img} for img in images] if modality == 'vision_chunk' else images

        if mm_options is None:
            mm_options = {"image": ImageDummyOptions(count=count, width=width, height=height)}
        return _raw_mm_processor_inputs(processor, modality, count, build_mm_items,
                                        self.model_config_copy.max_model_len, mm_options)

    def _build_raw_video_processor_inputs(self, processor, count, width, height, num_frames, mm_options=None):
        """Build ProcessorInputs from dummy videos of exactly num_frames frames at WxH.

        Uses the model's own dummy-video builder (which attaches the video metadata the model's parser needs) without
        overrides, so no axis is capped and the model's resize picks the same grid as a real video of this shape.
        """

        def build_mm_items():
            return processor.dummy_inputs._get_dummy_videos(width=width,
                                                            height=height,
                                                            num_frames=num_frames,
                                                            num_videos=count)

        if mm_options is None:
            mm_options = {"video": VideoDummyOptions(count=count, width=width, height=height, num_frames=num_frames)}
        return _raw_mm_processor_inputs(processor, 'video', count, build_mm_items, self.model_config_copy.max_model_len,
                                        mm_options)

    def _get_mm_warmup_processor(self):
        if self._mm_warmup_processor is None:
            self._mm_warmup_processor = self.mm_registry.create_processor(self.model_config_copy)

        return self._mm_warmup_processor

    def _get_mm_dummy_batch(
        self,
        modality: str,
        image_args: int,
        width: int,
        height: int,
        count_override: int | None = None,
        cap_video: bool = False,
    ) -> BatchedTensorInputs:
        """Dummy data for profiling and precompiling multimodal models."""
        assert self.mm_budget is not None
        if self.get_model().vision_bucket_manager.is_batch_based:
            batch = image_args
            count = 1
        else:
            mm_options = self._resolve_mm_limit_options(self.model_config.get_multimodal_config(), modality)
            count = mm_options.count if mm_options and hasattr(mm_options, 'count') else 1
            if count is None:
                count = 999  # vllm#69098: an entry without a count (was 999), as get_limit_per_prompt reads it
            if count_override is not None:
                count = count_override
            batch = count

        # Get num_frames for video modality
        num_frames = None
        if modality == 'video':
            mm_config_options = self.model_config.get_multimodal_config().limit_per_prompt.get(modality)
            if mm_config_options and hasattr(mm_config_options, 'num_frames'):
                num_frames = mm_config_options.num_frames

        # Use the common helper to get dummy inputs with custom dimensions
        dummy_mm_inputs = self._get_dummy_mm_inputs_with_options(
            modality=modality,
            count=count,
            width=width,
            height=height,
            num_frames=num_frames,
            cap_video=cap_video,
        )

        dummy_mm_item = dummy_mm_inputs["mm_kwargs"][modality][0]
        # We use the cache so that the item is saved to the cache,
        # but not read from the cache
        assert dummy_mm_item is not None, "Item should not already be cached"

        return next(mm_kwargs_group for _, _, mm_kwargs_group in group_and_batch_mm_kwargs(
            [(modality, dummy_mm_item)] * batch,
            device=self.device,
            pin_memory=self.pin_memory,
        ))

    def _resolve_mm_limit_options(self, mm_config, modality):
        """limit_per_prompt options for `modality`, with a generic-key fallback.

        Native-resolution towers report their own modality (Kimi:
        'vision_chunk'), but operators usually configure the per-prompt count
        under the generic CLI key 'image'/'video'
        (--limit-mm-per-prompt '{"image": {"count": 20}}'). Without the
        fallback, limit_per_prompt.get('vision_chunk') returns None and count
        silently defaults to 1 -> warmup compiles only the 1-item graph and
        every real (N-item) request recompiles. Prefer the exact-modality
        entry; fall back to 'image'/'video' only when it is absent.
        """
        if mm_config is None:
            return None
        mm_options = mm_config.limit_per_prompt.get(modality)
        if mm_options is not None:
            return mm_options
        fallback_keys: tuple[str, ...]
        if modality in ('image', 'vision_chunk'):
            fallback_keys = ('image', 'video')
        elif modality == 'video':
            fallback_keys = ('video', 'image')
        else:
            fallback_keys = ()
        for key in fallback_keys:
            mm_options = mm_config.limit_per_prompt.get(key)
            if mm_options is not None:
                return mm_options
        return None

    def warmup_multimodal_graphs(self, buckets):
        if not self.is_first_pp_rank:
            # Only the first PP rank runs the encoder; later ranks have no vision tower.
            return

        phase = 'Graph/Multimodal'
        from vllm.multimodal.encoder_budget import MultiModalBudget
        self.mm_budget = MultiModalBudget(
            self.vllm_config,
            self.mm_registry,
        ) if self.supports_mm_inputs else None
        vision_bucket_manager = self.get_model().vision_bucket_manager
        is_batch_based = vision_bucket_manager.is_batch_based
        mm_config = self.model_config.get_multimodal_config()

        is_image_warmup = (mm_config is not None and mm_config.limit_per_prompt.get("image") is not None
                           and "image" in self.mm_budget.mm_limits and self.mm_budget.mm_limits['image'] != 0)
        # Video warmup needs an explicit video count. Without one the limit is now the model's default (vllm#69098),
        # not 999, so check the count itself to keep skipping as before.
        is_video_warmup = (mm_config is not None
                           and getattr(mm_config.limit_per_prompt.get("video"), 'count', None) is not None
                           and "video" in self.mm_budget.mm_limits and self.mm_budget.mm_limits['video'] != 999)
        # Get width/height from config if available for warmup_lists
        warmup_lists = []

        # Collect explicit warmup resolutions (raw pixel WxH) from both
        # sources and union them:
        #   - VLLM_MULTIMODAL_RESOLUTIONS="1024x768,768x1024" (multi-res)
        #   - limit_mm_per_prompt.<modality>.{width,height}    (single res)
        explicit_resolutions: list[tuple[int, int, int | tuple[int, int] | None]] = []
        if not is_batch_based:
            explicit_resolutions.extend(getattr(vision_bucket_manager, 'multimodal_resolutions', []))

            if mm_config:
                for modality in self.mm_budget.mm_limits:
                    mm_options = mm_config.limit_per_prompt.get(modality)
                    if mm_options is None:
                        continue
                    width = getattr(mm_options, 'width', None)
                    height = getattr(mm_options, 'height', None)
                    if width is not None and height is not None:
                        explicit_resolutions.append((width, height, None))

        # Non-batch models warm the guessed aspect-ratio shapes (count 1) from
        # vision.py buckets, plus the explicit operator resolutions on top.
        if not is_batch_based:
            guessed_resolutions: list[tuple[int, int, int | tuple[int, int] | None]] = []
            if len(buckets) > 0:
                patch_size = int(self.get_patch_size_from_model())
                guessed_resolutions = [
                    (w, h, 1) for (w, h) in vision_bucket_manager.bucket_to_image_resolution(patch_size=patch_size)
                ]
            # Dedupe, guessed shapes first.
            warmup_lists = list(dict.fromkeys(guessed_resolutions + explicit_resolutions))
            if explicit_resolutions:
                logger.info(
                    "Using explicit multimodal warmup resolutions (width, "
                    "height, count[None=max|N=pin|(lo,hi)=range]): %s", explicit_resolutions)
            elif not warmup_lists:
                # Native-resolution tower with empty patch-count buckets (e.g.
                # Gemma4/Kimi/Qwen3.5) and no operator-supplied resolutions:
                # nothing gets warmed and every resolution recompiles on its
                # first real request. Make this visible rather than silent.
                logger.warning("No multimodal warmup resolutions for this "
                               "native-resolution vision tower: patch-count buckets are "
                               "empty and neither VLLM_MULTIMODAL_RESOLUTIONS nor "
                               "limit-mm-per-prompt width/height is set. The vision-tower "
                               "graph will recompile on the first request at each "
                               "resolution. Set VLLM_MULTIMODAL_RESOLUTIONS (e.g. "
                               "\"1024x768,864x480x1-20\") to precompile your production "
                               "resolutions.")
        for modality, max_items in self.mm_budget.mm_limits.items():
            if modality == 'image' and not is_image_warmup or modality == 'video' \
                and not is_video_warmup:
                continue
            phase = f'Graph/Multimodal({modality})'
            candidates = buckets if is_batch_based else warmup_lists
            explicit_set = set(explicit_resolutions)
            mm_options = self._resolve_mm_limit_options(mm_config, modality)
            user_max_count = mm_options.count if mm_options and hasattr(mm_options, 'count') else 1
            if user_max_count is None:
                user_max_count = 999  # vllm#69098: an entry without a count (was 999), as get_limit_per_prompt reads it
            # A limit of 0, the modality's own or the 'image'/'video' entry it falls back to, leaves no item to warm.
            if max_items == 0 or user_max_count == 0:
                continue

            # Count graphs as we go (one per item count per resolution) and warn
            # once when the running total crosses the threshold. Wide count
            # ranges in VLLM_MULTIMODAL_RESOLUTIONS multiply this quickly, so
            # this lets an operator who set e.g. "...x1-50" know why warmup is
            # taking a while.
            graph_count = 0
            warned_graph_count = False
            for idx in range(len(candidates)):
                counts_to_warm: list[int | None]
                if is_batch_based:
                    image_args = candidates[idx]
                    width = 896  # pixels as in gemma3 config
                    height = 896  # pixels as in gemma3 config
                    counts_to_warm = [None]
                else:
                    image_args = None
                    width, height, count_spec = candidates[idx]
                    if isinstance(count_spec, tuple):
                        lo, hi = count_spec
                        counts_to_warm = list(range(lo, min(hi, user_max_count) + 1))
                    elif count_spec is not None:
                        counts_to_warm = [min(count_spec, user_max_count)]
                    else:
                        counts_to_warm = [user_max_count]
                    # Warn only for operator resolutions; guessed shapes are
                    # intentionally count-1.
                    if candidates[idx] in explicit_set \
                            and len(counts_to_warm) == 1 and user_max_count > 1 \
                            and self.cache_config.enable_prefix_caching:
                        logger.warning(
                            "VLLM_MULTIMODAL_RESOLUTIONS warms a single item "
                            "count (%d) for %dx%d, but prefix caching is "
                            "enabled: cached image embeds make the per-call "
                            "uncached count vary in [1, %d], so other counts "
                            "will recompile at runtime. Declare a range "
                            "(e.g. \"%dx%dx1-%d\") to warm them.", counts_to_warm[0], width, height, user_max_count,
                            width, height, user_max_count)
                graph_count += len(counts_to_warm)
                if not warned_graph_count and graph_count > _MM_WARMUP_GRAPH_WARN_THRESHOLD:
                    warned_graph_count = True
                    logger.warning(
                        "Multimodal warmup will compile over %d %s graphs (one "
                        "per item count per resolution). Wide count ranges in "
                        "VLLM_MULTIMODAL_RESOLUTIONS multiply this and can make "
                        "warmup slow and memory-heavy; declare only the counts "
                        "your traffic actually sends.", _MM_WARMUP_GRAPH_WARN_THRESHOLD, modality)
                # Guessed shapes are per-frame image buckets: at num_frames they can exceed the largest bucket and
                # max_model_len, so they keep the upstream capped video. Explicit resolutions are warmed exactly.
                cap_video = candidates[idx] not in explicit_set
                for count in counts_to_warm:
                    batched_dummy_mm_inputs = self._get_mm_dummy_batch(modality,
                                                                       image_args=image_args,
                                                                       width=width,
                                                                       height=height,
                                                                       count_override=count,
                                                                       cap_video=cap_video)
                    dummy_encoder_outputs = \
                        self.model.embed_multimodal(
                        **batched_dummy_mm_inputs)
                    if is_batch_based:
                        sanity_check_mm_encoder_outputs(
                            dummy_encoder_outputs,
                            expected_num_items=candidates[idx],
                        )
                        self.graphed_buckets.add(candidates[idx])
                    batch_size = candidates[idx] if is_batch_based else count
                    self.log_warmup_multimodal(phase, idx, len(candidates), batch_size, 0, width, height)

        if bc.get_pt_compile_only_mode():
            _clear_vision_grid_caches(self.get_model())

    @staticmethod
    def _validation_prompt_buckets(prompt_buckets, all_buckets: bool) -> list:
        """The prompt buckets the validation warmup runs again, in warmup order.

        The warmup processes the largest seq_len FIRST, creating recipes in early
        compilations. Later, smaller seq_lens cause guard failures -> NEW
        compilations with symbolic guards that shadow the earlier ones at
        inference. By default this re-runs the largest seq_len (all num_blocks
        variants); with all_buckets every bucket, since a bucket warmed before any
        such recompilation is shadowed too, e.g. (1, 3072, 0) by the graphs that
        (1, 2048, 0) compiles.
        """
        if all_buckets or not prompt_buckets:
            return list(prompt_buckets)
        max_seq_len = max(b[1] for b in prompt_buckets)
        return [b for b in prompt_buckets if b[1] == max_seq_len]

    def _validation_warmup(self, kv_caches, compile_only_mode_context) -> None:
        """Validation warmup: run buckets again at the end of warmup.

        Heterogeneous layers (e.g. Llama4 mix of MoE/MLP feed_forward types) run
        the largest prompt buckets and the smallest decode bucket again outside
        compile-only mode, to trigger torch.compile guard specializations. With
        prompt_validation_warmup the pass covers every prompt bucket, in
        compile-only mode unless the layers are heterogeneous.
        """
        validate_all_prompts = get_config().prompt_validation_warmup
        if (self.model_config.enforce_eager or self.is_pooling_model
                or not (self._has_heterogeneous_layers or validate_all_prompts)):
            return
        logger.info("Running validation warmup to trigger guard specializations...")
        saved_graphed = self.graphed_buckets.copy()
        self.graphed_buckets.clear()

        # Re-run prompt buckets at the END of warmup, so that the NEWEST
        # dynamo compilations (which will be selected first at inference)
        # have Synapse recipes for their shapes (see _validation_prompt_buckets).
        prompt_buckets = self._validation_prompt_buckets(self.bucketing_manager.prompt_buckets, validate_all_prompts)
        if prompt_buckets:
            logger.info("Validation warmup: %s prompt buckets (seq_len %s)", len(prompt_buckets),
                        sorted({b[1]
                                for b in prompt_buckets}))
            # Shadowed graphs only lack the Synapse recipes for these shapes,
            # which compile-only mode builds without running the forwards;
            # heterogeneous layers specialize their guards in real runs.
            with (compile_only_mode_context()
                  if validate_all_prompts and not self._has_heterogeneous_layers else contextlib.nullcontext()):
                self.warmup_graphs(prompt_buckets, True, kv_caches)

        if self.bucketing_manager.decode_buckets:
            self.warmup_graphs([self.bucketing_manager.decode_buckets[0]], False, kv_caches)

        self.graphed_buckets = saved_graphed
        logger.info("Validation warmup complete.")

    @torch.inference_mode()
    def warmup_model(self) -> None:
        if not self.enable_bucketing:
            return

        self.bucketing_manager.generate_prompt_buckets()
        if not self.is_pooling_model:
            # For hybrid models where HPU kernel block size (attn_block_size)
            # differs from KV-cache block_size, decode buckets must be
            # generated in attn_block_size units because the runtime decode
            # path (_create_decode_input_data) computes num_blocks using
            # attn_block_size.  Scope the mutation to avoid affecting prompt
            # fallback paths that still need the original block_size.
            saved_block_size = self.bucketing_manager.block_size
            # Skip the 3x-physical clamp on the decode block range (keeping the
            # full, still-finite worst-case ceiling) for models whose decode
            # block references can reach that worst case, otherwise those
            # references miss the warmed buckets and recompile at runtime.
            # This covers:
            #   - inflated KV-cache block_size (Granite-4.0-H, attn != block),
            #   - GDN hybrids (e.g. Qwen3.5) whose virtual block splitting
            #     inflates the per-sequence block table,
            #   - mamba hybrids, and
            #   - interleaved sliding-window models (e.g. Gemma4) whose global
            #     layers keep full-context block tables.
            # attn_block_size == block_size for GDN/interleaved-SWA models, so
            # this must not be detected via the block_size mismatch alone.
            # Plain dense models keep the clamp, which bounds first-decode
            # warmup memory.
            self.bucketing_manager.skip_decode_block_clamp = (self.attn_block_size != self.block_size
                                                              or self.num_gdn > 0 or self.num_mamba_like_layers > 0
                                                              or self.interleaved_sliding_window)
            # Gemma4's compiled decode graph is incorrect at padded batch size 1.
            self.bucketing_manager.min_decode_bs = 2 if self._get_model_type() == "gemma4" else 1
            # Hybrids run contiguous PA without the defragmenter (see
            # OnlineDefragmenter), so any decode batch may reach the pool size.
            self.bucketing_manager.decode_full_block_range = (self.is_kimi_k3 and self.use_contiguous_pa
                                                              and self.num_mamba_like_layers > 0)
            if self.attn_block_size != self.block_size:
                self.bucketing_manager.block_size = self.attn_block_size
            try:
                self.bucketing_manager.generate_decode_buckets()
            finally:
                self.bucketing_manager.block_size = saved_block_size
        else:
            self.bucketing_manager.decode_buckets = []

        if self.supports_mm_inputs:
            # Delayed multimodal buckets during warmup until model is loaded.
            from vllm_gaudi.extension.bucketing.vision import HPUVisionBucketManager
            self.get_model().vision_bucket_manager = HPUVisionBucketManager(get_config().model_type)
            msg = (f"Multimodal bucket : {self.get_model().vision_bucket_manager.multimodal_buckets}")
            logger.info(msg)
        if self.is_pooling_model:
            max_bucket = self.bucketing_manager.prompt_buckets[-1][0]
        else:
            max_bucket = max(self.bucketing_manager.decode_buckets[-1][0], self.bucketing_manager.prompt_buckets[-1][0])
        if not self.is_pooling_model and not self.num_mamba_like_layers \
            and max_bucket > self.input_batch.max_num_reqs:
            input_batch_bkp = self.input_batch
            # This batch also serves after warmup unless it is restored below, so it needs working processors.
            self.input_batch = InputBatch(
                max_num_reqs=self.bucketing_manager.decode_buckets[-1][0],
                max_model_len=self.max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=[self.block_size],
                kernel_block_sizes=[self.block_size],
                logitsprocs=self._build_logitsprocs(self.bucketing_manager.decode_buckets[-1][0]),
                **self._thinking_budget_args(),
            )

        if not self.is_pooling_model:
            self.defragmenter = OnlineDefragmenter(self.kv_caches,
                                                   self.block_size,
                                                   hybrid=self.is_kimi_k3 and self.num_mamba_like_layers > 0)
        # Profiling
        prompt_profile_cfg, decode_profile_cfg = self._read_profiling_cfg()
        if prompt_profile_cfg or decode_profile_cfg:
            self._generate_profiling(prompt_profile_cfg, decode_profile_cfg)
            raise AssertionError("Finished profiling")
        kv_caches = self.kv_caches

        if not htorch.utils.internal.is_lazy() and not self.model_config.enforce_eager:
            multiplier = 5 if self.compile_config.regional_compilation else 1
            if self.compile_config.regional_compilation and self.is_kimi_k3:
                # all decoder layers share one code object; per-layer python ints (Kimi-K3 attn_res) are guarded
                multiplier *= attn_res_layer_variants(self.model.modules())
            dsa_variants = sum(
                len(self._dsa_warmup_req_blocks(bs, blocks, self.attn_block_size))
                for bs, _, blocks in self.bucketing_manager.decode_buckets)
            cache_size_limit = 1 + multiplier * (len(self.bucketing_manager.prompt_buckets) +
                                                 len(self.bucketing_manager.decode_buckets) + dsa_variants)
            torch._dynamo.config.cache_size_limit = max(cache_size_limit, torch._dynamo.config.cache_size_limit)
            # Multiply by 8 to follow the original default ratio between
            # the cache_size_limit and accumulated_cache_size_limit
            torch._dynamo.config.accumulated_cache_size_limit = max(cache_size_limit * 8,
                                                                    torch._dynamo.config.accumulated_cache_size_limit)

        if self.skip_warmup:
            logger.info("Skipping warmup...")
            return

        self.profiler.start('internal', 'warmup')
        start_mem = HabanaMemoryProfiler.current_device_memory_usage()
        start_time = time.perf_counter()

        use_torch_compile = (not htorch.utils.internal.is_lazy() and not self.model_config.enforce_eager)
        mm_warmup_outside = gaudi_envs.VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY
        if self.supports_mm_inputs and (not use_torch_compile or mm_warmup_outside):
            self.warmup_multimodal_graphs(self.get_model().vision_bucket_manager.multimodal_buckets)

        compile_only_mode_context = functools.partial(bc.env_setting, "PT_COMPILE_ONLY_MODE", True)
        can_use_compile_only_mode = True
        try:
            with compile_only_mode_context():
                pass
            logger.debug("Using PT_COMPILE_ONLY_MODE.")
        except KeyError:
            can_use_compile_only_mode = False
            logger.warning('Cannot use PT_COMPILE_ONLY_MODE. '
                           'Warmup time will be negatively impacted. '
                           'Please update Gaudi Software Suite.')
        with compile_only_mode_context() if can_use_compile_only_mode else contextlib.nullcontext():
            if self.supports_mm_inputs and use_torch_compile and not mm_warmup_outside:
                self.warmup_multimodal_graphs(self.get_model().vision_bucket_manager.multimodal_buckets)

            if not self.model_config.enforce_eager:
                if self.is_pooling_model:
                    # Pooling runs each prompt as its own context-free forward (_prepare_inputs_for_pooling),
                    # so only the query length of a prompt bucket matters.
                    query_lens = {query_len for _, query_len, _ in self.bucketing_manager.prompt_buckets}
                    prompt_buckets = [(1, query_len, 0) for query_len in sorted(query_lens)]
                else:
                    assert self.mem_margin is not None, \
                        ("HabanaWorker.determine_num_available_blocks needs "
                         "to be called before warming up the model.")

                    if self.is_last_pp_rank:
                        # Only the last PP rank holds the LM head and samples.
                        self.warmup_sampler()
                    self.defragmenter.warmup()
                    prompt_buckets = self.bucketing_manager.prompt_buckets

                # TODO(kzawora): align_workers
                mem_post_prompt, prompt_batch_seq, prompt_captured_all = \
                    self.warmup_graphs(prompt_buckets, True, kv_caches)
                self.log_graph_warmup_summary(prompt_buckets, True, mem_post_prompt)
                if not self.is_pooling_model:
                    mem_post_decode, decode_batch_seq, decode_captured_all = \
                      self.warmup_graphs(
                          self.bucketing_manager.decode_buckets, False, kv_caches)
                    self.log_graph_warmup_summary(self.bucketing_manager.decode_buckets, False, mem_post_decode)

        if can_use_compile_only_mode:
            self._validation_warmup(kv_caches, compile_only_mode_context)

        end_time = time.perf_counter()
        end_mem = HabanaMemoryProfiler.current_device_memory_usage()
        if os.getenv('VLLM_FULL_WARMUP', 'false').strip().lower() in ("1", "true"):
            # Since the model is warmed up for all possible tensor sizes,
            # Dynamo can skip checking the guards
            torch.compiler.set_stance(skip_guard_eval_unsafe=True)
        elapsed_time = end_time - start_time
        msg = (f"Warmup finished in {elapsed_time:.0f} secs, "
               f"allocated {format_bytes(end_mem - start_mem)} of device memory")
        logger.info(msg)
        self.profiler.end()
        if self.use_async_spec_decode:
            # The last dummy step must not look like the previous step of the
            # first real one (_async_spec_shift).
            self._reset_async_spec_state()

        if not (self.num_mamba_like_layers or self.is_pooling_model) \
             and max_bucket > self.input_batch.max_num_reqs:
            self.input_batch = input_batch_bkp
        # NOTE(kzawora): This is a nasty workaround - for whatever cache_utils-related reason,
        # reusing defragmenter used in warmup causes accuracy drops, which is why we re-create
        # and re-initialize it.
        if not self.is_pooling_model:
            self.defragmenter = OnlineDefragmenter(self.kv_caches,
                                                   self.block_size,
                                                   hybrid=self.is_kimi_k3 and self.num_mamba_like_layers > 0)

    def shutdown_inc(self, suppress=suppress, finalize_calibration=finalize_calibration):
        global shutdown_inc_called
        if shutdown_inc_called:
            return
        shutdown_inc_called = True
        can_finalize_inc = False
        with suppress(AttributeError):
            can_finalize_inc = self._is_quant_with_inc() and \
                (self.model.model is not None) and \
                self.inc_initialized_successfully and \
                not self._is_inc_finalized
        if can_finalize_inc:
            finalize_calibration(self.model.model)
            self._is_inc_finalized = True

    def __del__(self):
        self.shutdown_inc()

    @torch.inference_mode()
    def profile_run(self, initialize_only=False) -> None:
        if initialize_only:
            return

        if any(isinstance(lc.spec, MambaSpec) for lc in self.get_kv_cache_layer_configs().values()):
            # dummy preparation is not working for hybrid models
            return

        # Skip profile run on decode instances
        if (self.vllm_config.kv_transfer_config is not None and self.vllm_config.kv_transfer_config.is_kv_consumer):
            return

        max_batch_size = max(1, min(self.max_num_seqs, self.max_num_tokens // self.max_model_len))
        if self.supports_mm_inputs:
            # Using batch_size 1 for profiling multimodal models
            max_batch_size = 1

        # Run a simple profile scenario using the existing dummy run infrastructure
        if self.max_model_len < self.max_num_batched_tokens:
            prompt_cfg = (max_batch_size, self.max_model_len, 0)
        else:
            # Assume bs=1 with max context for profile run
            prompt_cfg = (1, self.max_num_batched_tokens,
                          (self.max_model_len - self.max_num_batched_tokens + self.block_size - 1) // self.block_size)
        decode_cfg = None
        self._prepare_dummy_scenario(prompt_cfg, decode_cfg)

    def _dummy_run(self, max_num_batched_tokens: int) -> None:
        assert max_num_batched_tokens == 1
        # when P/D disagg used, add dummy prefill run for prefiller instance
        if has_kv_transfer_group() and self.vllm_config.kv_transfer_config.is_kv_producer:
            prompt_cfg = 1, 1, 1
            decode_cfg = None
        else:
            prompt_cfg = None
            decode_cfg = 1, 1, 1
        # add dummy run
        self._prepare_dummy_scenario(prompt_cfg, decode_cfg)
        return

    def maybe_add_kv_sharing_layers_to_kv_cache_groups(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Add layers that re-use KV cache to KV cache group of its target layer.
        Mapping of KV cache tensors happens in the KV cache initialization.
        """
        if not self.shared_kv_cache_layers:
            # No cross-layer KV sharing, return
            return

        add_kv_sharing_layers_to_kv_cache_groups(
            self.shared_kv_cache_layers,
            kv_cache_config.kv_cache_groups,
        )

    def initialize_attn_backend(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize the attention backends and attention metadata builders.
        """
        if len(self.attn_groups) > 0:
            # Attention backends are already initialized
            return

        class AttentionGroupKey(NamedTuple):
            attn_backend: type[AttentionBackend]
            kv_cache_spec: KVCacheSpec

        def get_attn_backends_for_group(
            kv_cache_group_spec: KVCacheGroup,
        ) -> tuple[dict[AttentionGroupKey, list[str]], set[type[AttentionBackend]]]:
            layer_type = cast(type[Any], AttentionLayerBase)
            layers = get_layers_from_vllm_config(self.vllm_config, layer_type, kv_cache_group_spec.layer_names)
            attn_backends = {}
            attn_backend_layers = collections.defaultdict(list)
            # Dedupe based on full class name; this is a bit safer than
            # using the class itself as the key because when we create dynamic
            # attention backend subclasses (e.g. ChunkedLocalAttention) unless
            # they are cached correctly, there will be different objects per
            # layer.
            for layer_name in kv_cache_group_spec.layer_names:
                attn_backend = layers[layer_name].get_attn_backend()

                if layer_name in self.kv_sharing_fast_prefill_eligible_layers:
                    attn_backend = create_fast_prefill_custom_backend(
                        "FastPrefill",
                        attn_backend,  # type: ignore[arg-type]
                    )

                full_cls_name = attn_backend.full_cls_name()
                # Shared layers carry their target's spec (add_kv_sharing_layers_to_kv_cache_groups).
                layer_kv_cache_spec = kv_cache_group_spec.kv_cache_specs[layer_name]
                key = (full_cls_name, layer_kv_cache_spec)
                attn_backends[key] = AttentionGroupKey(attn_backend, layer_kv_cache_spec)
                attn_backend_layers[key].append(layer_name)
            return (
                {
                    attn_backends[k]: v
                    for k, v in attn_backend_layers.items()
                },
                set(group_key.attn_backend for group_key in attn_backends.values()),
            )

        def create_attn_groups(
            attn_backends_map: dict[AttentionGroupKey, list[str]],
            kv_cache_group_id: int,
        ) -> list[AttentionGroup]:
            attn_groups: list[AttentionGroup] = []
            for (attn_backend, kv_cache_spec), layer_names in attn_backends_map.items():
                attn_group = AttentionGroup(
                    attn_backend,
                    layer_names,
                    kv_cache_spec,
                    kv_cache_group_id,
                )

                attn_groups.append(attn_group)
            return attn_groups

        attention_backend_maps = []
        attention_backend_list = []
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            attn_backends = get_attn_backends_for_group(kv_cache_group_spec)
            attention_backend_maps.append(attn_backends[0])
            attention_backend_list.append(attn_backends[1])

        # Resolve cudagraph_mode before actually initialize metadata_builders
        # self._check_and_update_cudagraph_mode(
        #     attention_backend_list, kv_cache_config.kv_cache_groups
        # )

        for i, attn_backend_map in enumerate(attention_backend_maps):
            self.attn_groups.append(create_attn_groups(attn_backend_map, i))

    def _kv_cache_spec_attn_group_iterator(self) -> collections.abc.Iterator[AttentionGroup]:
        if not self.kv_cache_config.kv_cache_groups:
            return
        for attn_groups in self.attn_groups:
            yield from attn_groups

    def _update_hybrid_attention_mamba_layout(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """
        Update the layout of attention layers from (2, num_blocks, ...) to
        (num_blocks, 2, ...).

        Args:
            kv_caches: The KV cache buffer of each layer.
        """

        for group in self._kv_cache_spec_attn_group_iterator():
            kv_cache_spec = group.kv_cache_spec
            for layer_name in group.layer_names:
                kv_cache = kv_caches[layer_name]
                if isinstance(kv_cache_spec, AttentionSpec):
                    # kv_cache is a tuple: (key_cache, value_cache, key_scales, value_scales)
                    key_cache = kv_cache[0] if isinstance(kv_cache, (tuple, list)) else kv_cache
                    # TODO: check if this scenario is even possible
                    if hasattr(key_cache, 'shape') and key_cache.shape[0] == 2:
                        print(f'{layer_name} kv_cache shape {kv_cache.shape}')
                        assert kv_cache.shape[1] != 2, ("Fail to determine whether the layout is "
                                                        "(2, num_blocks, ...) or (num_blocks, 2, ...) for "
                                                        f"a tensor of shape {kv_cache.shape}")
                        hidden_size = kv_cache.shape[2:].numel()
                        kv_cache.as_strided_(
                            size=kv_cache.shape,
                            stride=(hidden_size, 2 * hidden_size, *kv_cache.stride()[2:]),
                        )

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        self._compact_gdn_group_ids.clear()
        self._compact_gdn_group_offset.clear()
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self._mamba_reads_chunk_grid = mamba_reads_chunk_grid(kv_cache_config)
        self.is_encoder_only_attn = False
        self.may_add_encoder_only_layers_to_kv_cache_config()
        if self.num_mamba_like_layers > 0:
            if self.num_gdn == 0:
                # Granite 4.0-H (non-GDN mamba hybrid): the platform inflates
                # cache_config.block_size to 528 (no prefix caching) for mamba
                # page alignment, and the attention kernel runs at that size.
                # Align self.block_size and the bucketing manager to the same
                # value so decode bucketing matches the kernel granularity.
                # Without this they stay at 128 (split-brain: 528 kernel vs
                # 128 bucketing), causing "not warmed-up" recompilations and
                # non-deterministic tool-calling output.
                # GDN hybrids (e.g. Qwen3.5) are intentionally left untouched:
                # their KV-manager block_size is inflated (e.g. 1152) but the
                # HPU kernel operates at 128-token granularity via virtual
                # block splitting, so self.block_size must stay at 128.
                self.block_size = self.vllm_config.cache_config.block_size
                if self.enable_bucketing:
                    self.bucketing_manager.block_size = self.block_size
            maybe_set_mamba_kv_cache_groups_ids(self.model, self.kv_cache_config)
            if self.is_kimi_k3:
                maybe_tag_kda_cache_groups(self.model, self.kv_cache_config)
        self.initialize_attn_backend(kv_cache_config)

        # Reinitialize the input batch with the correct block sizes for all
        # KV cache groups.  For GDN/linear_attention we additionally compute
        # kernel block sizes; for other hybrid (mamba) models we still need to
        # reinitialize so that MultiGroupBlockTable has one entry per group.
        #kernel_block_sizes: list[int] = []
        # Stays empty without mamba-like layers: their block tables are not
        # split into kernel blocks.
        kernel_block_size_by_gid: dict[int, int] = {}
        sliding_group_ids = sorted(gid for gid, group in enumerate(kv_cache_config.kv_cache_groups)
                                   if _is_sliding_attn_group(group))
        has_sliding_attn_groups = bool(sliding_group_ids)
        if self.num_gdn > 0 or self.num_mamba_like_layers > 0 or has_sliding_attn_groups:
            # One entry per group, also for the runner-only encoder-only group,
            # which the input batch does not hold: drop it.
            kernel_block_sizes = prepare_kernel_block_sizes(kv_cache_config, self.attn_groups)
            kernel_block_size_by_gid = {
                gid: kernel_block_sizes[gid]
                for gid, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups)
                if not _is_encoder_only_group(kv_cache_group)
            }
            self.may_reinitialize_input_batch(kv_cache_config, list(kernel_block_size_by_gid.values()))

            selected_attn_kernel_sizes = [
                kernel_block_size_by_gid[gid] for gid, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups)
                if _is_full_attn_group(kv_cache_group)
            ]
            if has_sliding_attn_groups and selected_attn_kernel_sizes:
                # The window metadata machinery treats the sliding and
                # full-attention kernel granularities as one decode_block_size.
                sliding_kernel_sizes = [kernel_block_size_by_gid[gid] for gid in sliding_group_ids]
                if any(k != selected_attn_kernel_sizes[0] for k in sliding_kernel_sizes):
                    raise NotImplementedError(
                        "Window-sized KV storage needs the sliding and full-attention groups to share one kernel "
                        f"block size; full={selected_attn_kernel_sizes} sliding={sliding_kernel_sizes}.")
            # Multi sliding-group routing: with more than one sliding group
            # (upstream's n:1 grouping at a skewed layer ratio), every sliding
            # layer must read/write through ITS OWN group's window rows (each
            # group's table holds its own block ids), so the window metadata
            # carries per-group slot/id tensors and each layer impl picks its
            # slice. Annotate the impls while group membership is at hand.
            for k, gid in enumerate(sliding_group_ids):
                for layer_name in kv_cache_config.kv_cache_groups[gid].layer_names:
                    attn_module = self.vllm_config.compilation_config.static_forward_context.get(layer_name)
                    impl = getattr(attn_module, 'impl', None) if attn_module is not None else None
                    if impl is not None:
                        impl.window_group_index = k
            if selected_attn_kernel_sizes:
                self.attn_block_size = selected_attn_kernel_sizes[0]
                if len(set(selected_attn_kernel_sizes)) > 1:
                    logger.warning(
                        "Multiple FullAttention kernel block sizes selected: %s. "
                        "Using %d for decode metadata.",
                        selected_attn_kernel_sizes,
                        self.attn_block_size,
                    )
        elif self.is_encoder_only_attn:
            kernel_block_sizes = []
            self.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)

        kv_caches: dict[str, torch.Tensor] = {}
        num_blocks = 0

        # Pre-count GDN groups for compact allocation (shared by both
        # hybrid and naive_mamba_cache_sharing paths).
        if self.num_mamba_like_layers > 0 and self._compact_gdn_enabled:
            self._num_gdn_groups = sum(1 for g in kv_cache_config.kv_cache_groups
                                       if is_mamba_group(g) and g.kv_cache_specs
                                       and next(iter(g.kv_cache_specs.values())).mamba_type in _GDN_MAMBA_TYPES)
        # Profiling may request more sequences than max_num_seqs
        # (e.g. VLLM_PROFILE_DECODE=16,64 with max_num_seqs=1).
        # Ensure GDN compact tensors and free-list are large enough.
        profile_bs = self._original_max_num_seqs
        for env_key in ("VLLM_PROFILE_PROMPT", "VLLM_PROFILE_DECODE"):
            cfg = os.environ.get(env_key)
            if cfg:
                profile_bs = max(profile_bs, int(cfg.split(",")[0]))
        self._gdn_max_reqs = max(self._original_max_num_seqs, profile_bs)

        # Mamba/GDN state tensors, keyed by (spec, position within the group).
        # Before vLLM #51718 a KVCacheTensor.shared_by listed at most one layer
        # per group, so propagating one state tensor across it gave every layer
        # of a group its own storage while layers at the same position in
        # different groups shared one. #51718 turned that field into `.layers`,
        # which coalesces *all* of a group's layers at distinct byte offsets, so
        # propagating across it now collapses a whole group onto one state.
        # State slots are selected per group (compact GDN:
        # base_slot * num_gdn_groups + g_offset + 1; otherwise the group's own
        # block table), so only the tensor identity can separate layers inside a
        # group. Key by position to restore the pre-#51718 sharing.
        mamba_state_cache: dict[tuple, tuple[torch.Tensor, ...]] = {}
        # Real attention rows (excluding the pad row) when virtual block
        # splitting allocates the attention caches in kernel blocks.
        num_attn_kernel_blocks: Optional[int] = None

        def _mamba_state_tensors(spec: MambaSpec, layer_pos: int, num_slots: int) -> tuple[torch.Tensor, ...]:
            key = (spec, layer_pos, num_slots)
            tensors = mamba_state_cache.get(key)
            if tensors is None:
                tensors = tuple(
                    torch.zeros((num_slots, *shape), dtype=dtype, device=self.device)
                    for shape, dtype in zip(spec.shapes, spec.dtypes))
                mamba_state_cache[key] = tensors
            return tensors

        if self.use_hybrid_cache and self.num_mamba_like_layers > 0:
            # Build layer_name -> spec lookup for skipping raw buffer
            # allocation for GDN/linear_attention groups (they use
            # contiguous tensors instead).
            _layer_spec: dict[str, KVCacheSpec] = {}
            for group in kv_cache_config.kv_cache_groups:
                _layer_spec.update(group.kv_cache_specs)

            def _needs_raw_buffer(kv_cache_tensor) -> bool:
                """Return False when every layer in this tensor will allocate
                its own storage (AttentionSpec creates separate kc/vc;
                GDN/linear_attention MambaSpec uses contiguous tensors).
                Only standard Mamba2 MambaSpec needs the raw shared buffer
                for as_strided views.
                Note: GDN/linear_attention cannot use as_strided because
                torch.compile's aot_autograd does not support input mutations
                on views with different dtypes (the raw buffer is bf16 but
                GDN states may be float32)."""
                for ln in kv_cache_tensor.layers:
                    spec = _layer_spec.get(ln)
                    if isinstance(spec, AttentionSpec):
                        continue
                    if isinstance(spec, MambaSpec) and \
                            spec.mamba_type in _GDN_MAMBA_TYPES:
                        continue
                    if isinstance(spec, MambaSpec) and len(set(spec.dtypes)) > 1:
                        # Mixed-dtype standard Mamba2 (e.g. Nemotron-H: bf16
                        # conv_state + float32 ssm_state) gets its own
                        # contiguous tensors below, not as_strided views of the
                        # shared raw buffer — aot_autograd rejects in-place
                        # mutation of differently-typed views of one input.
                        continue
                    # Standard Mamba2 (uniform dtype) or unknown spec — needs
                    # raw buffer for the as_strided interleaved layout.
                    return True
                return False

            for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
                if not _needs_raw_buffer(kv_cache_tensor):
                    continue
                # Pad by one dummy block sized to THIS tensor's spec. Its
                # coalesced layers share one (standard Mamba2) spec; group 0 may
                # be a smaller attention spec in hybrid models and under-pad the
                # buffer, letting the last as_strided view run past the end.
                raw_spec = _layer_spec[kv_cache_tensor.layers[0]]
                size = kv_cache_tensor.size + raw_spec.page_size_bytes
                tensor = torch.zeros(size // 2, dtype=torch.bfloat16, device=self.device)
                for layer_name in kv_cache_tensor.layers:
                    kv_caches[layer_name] = tensor

            for group_idx, group in enumerate(kv_cache_config.kv_cache_groups):
                is_full_attn = _is_full_attn_group(group)
                for layer_pos, (layer_name, kv_cache_spec) in enumerate(group.kv_cache_specs.items()):
                    # PR #51718: KVCacheTensor.size is now the total backing
                    # allocation across all layers (num_blocks * bytes_per_block),
                    # not a per-layer size. Use the engine block count directly.
                    num_blocks = kv_cache_config.num_blocks
                    if is_full_attn:
                        attn_kernel_block_size = kernel_block_size_by_gid[group_idx]
                        # Virtual block splitting: each scheduler block of
                        # spec.block_size tokens is split into
                        # spec.block_size/kernel_block_size kernel blocks.
                        # The flat tensor must accommodate all kernel blocks.
                        blocks_per_kv_block = kv_cache_spec.block_size // attn_kernel_block_size
                        num_kernel_blocks = num_blocks * blocks_per_kv_block
                        num_attn_kernel_blocks = max(num_attn_kernel_blocks or 0, num_kernel_blocks)
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(num_kernel_blocks + 1,
                                                                              attn_kernel_block_size,
                                                                              kv_cache_spec.num_kv_heads,
                                                                              kv_cache_spec.head_size)
                        logger.debug(
                            "Hybrid ATN alloc: layer=%s num_blocks=%d "
                            "spec_block_size=%d kernel_block_size=%d "
                            "blocks_per_kv=%d num_kernel_blocks=%d "
                            "kv_cache_shape=%s", layer_name, num_blocks, kv_cache_spec.block_size,
                            attn_kernel_block_size, blocks_per_kv_block, num_kernel_blocks, kv_cache_shape)
                        # here attn does not share kv cache tensor, so we create separate tensors
                        kc = torch.zeros(kv_cache_shape, dtype=kv_cache_spec.dtype, device=self.device)
                        # Kimi-K3 MLA keeps no value cache; other models allocate it as upstream.
                        vc = None if (self.is_kimi_k3 and self.model_config.use_mla) else torch.zeros(
                            kv_cache_shape, dtype=kv_cache_spec.dtype, device=self.device)
                        kv_caches[layer_name] = (kc, vc, None, None)
                    elif isinstance(kv_cache_spec, MambaSpec) and \
                            kv_cache_spec.mamba_type in _GDN_MAMBA_TYPES and \
                            self._compact_gdn_enabled:
                        # GDN/linear_attention: compact allocation.
                        # GDN layers cannot as_strided-split one raw state
                        # buffer (aot_autograd rejects in-place mutation of
                        # mixed-dtype views), so each layer gets a
                        # contiguous state tensor. The (spec, layer_pos,
                        # num_slots) keying means layers at the same
                        # position with equal specs share one tensor across
                        # GDN groups; the row mapping stays collision-free
                        # because block ids are unique across KV cache
                        # groups (single BlockPool) under prefix caching,
                        # and the base-slot formula gives each group a
                        # disjoint row range inside the shared tensor
                        # otherwise.
                        # Without prefix caching each request owns private
                        # per-group slots (max_num_reqs * num_gdn_groups + 2,
                        # slot 0 unused, last slot for -1 padding).
                        # With prefix caching the rows mirror the shared
                        # block table directly (row b == block b), so
                        # num_blocks + 1 rows suffice — identical to the
                        # non-compact layout (row 0 is the null block's
                        # kernel zero guard, the final row is the dead -1
                        # pad reached by remainder(-1, total)).
                        self._compact_gdn_group_ids.add(group_idx)
                        if self.use_prefix_caching:
                            compact_total = num_blocks + 1
                        else:
                            compact_total = self._gdn_max_reqs * self._num_gdn_groups + 2
                        logger.debug(
                            "GDN compact tensor: %d rows (groups=%d, prefix_caching=%s, max_reqs=%d) "
                            "vs non-compact per-layer %d rows", compact_total, self._num_gdn_groups,
                            self.use_prefix_caching, self._gdn_max_reqs, num_blocks + 1)
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, compact_total)
                    elif isinstance(kv_cache_spec, MambaSpec) and \
                            kv_cache_spec.mamba_type in _GDN_MAMBA_TYPES:
                        # GDN/linear_attention: non-compact (baseline) allocation
                        # using contiguous tensors with num_blocks+1 slots.
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, num_blocks + 1)
                    elif isinstance(kv_cache_spec, MambaSpec) and \
                            len(set(kv_cache_spec.dtypes)) > 1:
                        # Mixed-dtype standard Mamba2 (e.g. Nemotron-H: bf16
                        # conv_state + float32 ssm_state). as_strided views of a
                        # single raw buffer would alias one storage with two
                        # dtypes; aot_autograd cannot compile the decode graph
                        # then ("input mutations on views with different
                        # dtypes"). Allocate separate contiguous tensors, like
                        # the GDN path above, so each state is its own input.
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, num_blocks + 1)
                    elif isinstance(kv_cache_spec, MambaSpec):
                        # Standard Mamba2 with uniform dtype: use the original
                        # as_strided interleaved layout from the raw shared
                        # buffer (same-dtype view mutations compile fine).
                        raw = kv_caches[layer_name]
                        offset = 0
                        state_tensors = []
                        for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
                            numel_per_block = math.prod(shape)
                            target_dtype_size = get_dtype_size(dtype)
                            # view raw bf16 buffer as target dtype
                            raw_view = raw.view(dtype) if dtype != raw.dtype else raw
                            target_shape = (num_blocks + 1, *shape)
                            stride_inner = []
                            s = 1
                            for d in reversed(shape):
                                stride_inner.append(s)
                                s *= d
                            stride_inner.reverse()
                            page_numel = kv_cache_spec.page_size_bytes // target_dtype_size
                            stride_block = page_numel
                            full_stride = (stride_block, *stride_inner)
                            storage_offset = offset // target_dtype_size
                            t = torch.as_strided(raw_view, target_shape, full_stride, storage_offset)
                            state_tensors.append(t)
                            offset += numel_per_block * target_dtype_size
                        kv_caches[layer_name] = tuple(state_tensors)
                    else:
                        pass
        elif self.use_naive_mamba_cache_sharing and self.num_mamba_like_layers > 0:
            for group_idx, group in enumerate(kv_cache_config.kv_cache_groups):
                is_full_attn = _is_full_attn_group(group)
                for layer_pos, (layer_name, kv_cache_spec) in enumerate(group.kv_cache_specs.items()):
                    # PR #51718: KVCacheTensor.size is now the total backing
                    # allocation across all layers (num_blocks * bytes_per_block),
                    # not a per-layer size. Use the engine block count directly.
                    num_blocks = kv_cache_config.num_blocks
                    if is_full_attn:
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(num_blocks + 1, kv_cache_spec.block_size,
                                                                              kv_cache_spec.num_kv_heads,
                                                                              kv_cache_spec.head_size)
                        # here attn does not share kv cache tensor, so we create separate tensors
                        kc = torch.zeros(kv_cache_shape, dtype=kv_cache_spec.dtype, device=self.device)
                        # Kimi-K3 MLA keeps no value cache; other models allocate it as upstream.
                        vc = None if (self.is_kimi_k3 and self.model_config.use_mla) else torch.zeros(
                            kv_cache_shape, dtype=kv_cache_spec.dtype, device=self.device)
                        kv_caches[layer_name] = (kc, vc, None, None)
                    elif isinstance(kv_cache_spec, MambaSpec) and \
                            kv_cache_spec.mamba_type in _GDN_MAMBA_TYPES and \
                            self._compact_gdn_enabled:
                        # GDN/linear_attention: compact allocation (see the
                        # hybrid loop above for the row layout).
                        self._compact_gdn_group_ids.add(group_idx)
                        if self.use_prefix_caching:
                            compact_total = num_blocks + 1
                        else:
                            compact_total = self._gdn_max_reqs * self._num_gdn_groups + 2
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, compact_total)
                    elif isinstance(kv_cache_spec, MambaSpec) and \
                            kv_cache_spec.mamba_type in _GDN_MAMBA_TYPES:
                        # GDN/linear_attention: non-compact (baseline) allocation.
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, num_blocks + 1)
                    elif isinstance(kv_cache_spec, MambaSpec):
                        kv_caches[layer_name] = _mamba_state_tensors(kv_cache_spec, layer_pos, num_blocks + 1)
                    else:
                        pass
        else:  # non-hybrid scenario
            # Uniform-page multi-group attention (e.g. window-sized sliding
            # storage for interleaved models): core reserves ONE backing that
            # every group overlays, with num_blocks shared-pool pages, so the
            # runner allocates that backing plus per-layer views. One
            # standalone num_blocks-page tensor per layer instead needs
            # len(groups)x the reserved memory and OOMs on device (the
            # PT_DEVMEM crash of the first #1832 device run).
            overlay: Optional[tuple[list[KVCacheGroup], int]] = None
            dynamic_kv_quant = (os.environ.get('QUANT_CONFIG', None) is not None
                                and os.environ.get('VLLM_DYNAMIC_KV_QUANT', None) is not None)
            if (not self.model_config.use_mla and not dynamic_kv_quant and not has_kv_transfer_group()):
                overlay = _uniform_page_attn_groups(kv_cache_config)
            overlay_kv_caches: dict[str, Any] = {}
            if overlay is not None:
                # The legacy loop below assigns the local only per layer;
                # with every layer placed on the overlay backings it would
                # stay 0 and corrupt the pad-id math downstream.
                num_blocks = kv_cache_config.num_blocks
                overlay_kv_caches, overlay_stats = allocate_overlay_kv_caches(kv_cache_config, overlay[0], overlay[1],
                                                                              kernel_block_size_by_gid,
                                                                              kv_cache_config.num_blocks, self.device,
                                                                              self.attn_backend.get_kv_cache_shape)
                kv_caches.update(overlay_kv_caches)
                logger.info("HPU overlay KV cache: %s", overlay_stats)
            for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
                for layer_name in kv_cache_tensor.layers:
                    if layer_name in overlay_kv_caches:
                        continue
                    # Per-layer spec: heterogeneous groups (e.g. Gemma4 with
                    # head_dim 256/512 and kv_heads 8/2) size each layer's KV
                    # storage from its own spec.
                    kv_cache_spec = None
                    kv_cache_group_idx = None
                    for gid, g in enumerate(kv_cache_config.kv_cache_groups):
                        if layer_name in g.kv_cache_specs:
                            kv_cache_group_idx = gid
                            kv_cache_spec = g.kv_cache_specs[layer_name]
                            break
                    assert kv_cache_spec is not None, f"No spec found for {layer_name}"

                    # PR #51718: KVCacheTensor.size is now the total backing
                    # allocation across all layers, so the old per-tensor
                    # `size // page_size_bytes` over-counts blocks by the layer
                    # count and OOMs. Use the engine block count directly; it is
                    # the authoritative per-layer block count for every model
                    # (including heterogeneous ones like Gemma4).
                    num_blocks = kv_cache_config.num_blocks
                    if isinstance(kv_cache_spec, AttentionSpec):
                        # Virtual block splitting (see the hybrid path above):
                        # when a hybrid group's page bytes made core scale this
                        # group's block size, the flat tensor holds
                        # spec.block_size // kernel_block_size kernel blocks
                        # per scheduler block.
                        attn_kernel_block_size = kernel_block_size_by_gid.get(kv_cache_group_idx)
                        if attn_kernel_block_size is None or attn_kernel_block_size > kv_cache_spec.block_size:
                            attn_kernel_block_size = kv_cache_spec.block_size
                        blocks_per_kv_block = kv_cache_spec.block_size // attn_kernel_block_size
                        num_kernel_blocks = num_blocks * blocks_per_kv_block
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(num_kernel_blocks + 1,
                                                                              attn_kernel_block_size,
                                                                              kv_cache_spec.num_kv_heads,
                                                                              kv_cache_spec.head_size)
                        v_cache_shape = None if self.model_config.use_mla else kv_cache_shape
                        dtype = kv_cache_spec.dtype
                        if dtype == torch.float8_e4m3fn and os.environ.get('QUANT_CONFIG', None) is not None and \
                            os.environ.get('VLLM_DYNAMIC_KV_QUANT', None) is not None and not self.model_config.use_mla:
                            create_dynamic_scales = True
                        else:
                            create_dynamic_scales = False
                        min_val = torch.finfo(torch.bfloat16).tiny
                        kv_scales_shape = list(kv_cache_shape)
                        kv_scales_shape[-1] = 1
                        key_cache = torch.zeros(kv_cache_shape, dtype=dtype, device=self.device)
                        # initialize scale tensor with minimal scale values
                        key_scales = \
                            torch.ones(kv_scales_shape, dtype=torch.bfloat16, device=self.device) * min_val \
                            if create_dynamic_scales else None
                        if v_cache_shape is not None:
                            value_cache = torch.zeros(v_cache_shape, dtype=dtype, device=self.device)
                            value_scales_on_T = \
                                torch.ones(kv_scales_shape, dtype=torch.bfloat16, device=self.device) * min_val \
                                if create_dynamic_scales else None
                            value_scales_on_hidden = torch.ones(
                                [num_kernel_blocks + 1, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size],
                                dtype=torch.bfloat16,
                                device=self.device) * min_val if create_dynamic_scales else None
                            value_scales = (value_scales_on_T,
                                            value_scales_on_hidden) if create_dynamic_scales else None
                        else:
                            value_cache = None
                            value_scales = None
                        kv_caches[layer_name] = (key_cache, value_cache, key_scales, value_scales)
                    elif isinstance(kv_cache_spec, MambaSpec):
                        state_tensors = []
                        for shape, dtype in zip(kv_cache_spec.shapes, kv_cache_spec.dtypes):
                            target_shape = (num_blocks + 1, *shape)
                            tensor = torch.zeros(target_shape, dtype=dtype, device=self.device)
                            state_tensors.append(tensor)
                        kv_caches[layer_name] = state_tensors
                    else:
                        raise ValueError(f"Unknown KV cache spec type for layer {layer_name}: {type(kv_cache_spec)}")

        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        # Set up cross-layer KV cache sharing
        if self.shared_kv_cache_layers:
            #logger.info("[KV sharing] Setting up tensor sharing for %s layers", len(self.shared_kv_cache_layers))
            for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
                kv_caches[layer_name] = kv_caches[target_layer_name]
        assert layer_names == set(kv_caches.keys()), "Some layers are not correctly initialized"
        bind_kv_cache(kv_caches, self.vllm_config.compilation_config.static_forward_context, self.kv_caches)

        # Attention block ids and decode block buckets are in kernel blocks of
        # attn_block_size. Under hybrid virtual block splitting the scheduler
        # id num_blocks is a real kernel block (the first one of scheduler block
        # num_blocks / blocks_per_kv_block), so padding tokens must target the
        # trailing pad row instead, or they overwrite a live request's KV.
        num_attn_blocks, _, _ = attn_pad_ids(num_blocks, num_attn_kernel_blocks if self.is_kimi_k3 else None,
                                             self.attn_block_size)
        self._num_attn_blocks = num_attn_blocks
        if self.enable_bucketing:
            # Contiguous PA buckets by the highest kernel block id + 1.
            self.bucketing_manager.num_hpu_blocks = num_attn_blocks if self.use_contiguous_pa else num_blocks

        self._PAD_BLOCK_ID = attn_pad_block_id(num_blocks, self.attn_block_size, kv_cache_config.kv_cache_groups,
                                               kernel_block_size_by_gid, kv_caches)
        self._PAD_SLOT_ID = self._PAD_BLOCK_ID * self.attn_block_size
        # The mamba state tensors have num_blocks + 1 slots.
        self._MAMBA_PAD_BLOCK_ID = num_blocks
        self._dummy_num_blocks = num_blocks

        # Initialize the GDN compact slot free-list.
        # The free-list contains base-slot IDs [0..max_num_reqs-1].
        # For request with base_slot `s` in group `g` (0-indexed within
        # compact groups), the tensor index is s * num_gdn_groups + g + 1.
        if self._compact_gdn_group_ids:
            self._compact_gdn_group_offset = {gid: i for i, gid in enumerate(sorted(self._compact_gdn_group_ids))}
            gdn_max_reqs = self._gdn_max_reqs
            if self.use_prefix_caching:
                # Block-mirror layout: state rows derive from the shared
                # block table on every step (row b == block b), so
                # per-request slot bookkeeping is bypassed (_update_states
                # skips it in this mode) and only the group offsets are
                # needed. Each tensor holds num_blocks + 1 rows (see the
                # allocation above); layers at the same position with equal
                # specs share one tensor across GDN groups, and the shared
                # BlockPool issues block ids unique across KV cache groups,
                # so the row mapping is collision-free.
                self._gdn_slot_free_list = []
                compact_total = num_blocks + 1
            else:
                self._gdn_slot_free_list = list(range(gdn_max_reqs - 1, -1, -1))
                compact_total = gdn_max_reqs * self._num_gdn_groups + 2
            self._gdn_req_to_base_slot.clear()
            logger.info("GDN compact: %d groups, prefix_caching=%s, rows_per_group_tensor=%d, free_list_len=%d",
                        len(self._compact_gdn_group_ids), self.use_prefix_caching, compact_total,
                        len(self._gdn_slot_free_list))

        if has_kv_transfer_group():
            # Registers the caches with the KV transfer group.
            # The stream copies the opt-in KV checksums to host; without async scheduling any HPU stream does.
            output_copy_stream = self.async_output_copy_stream or torch.hpu.Stream()
            self.kv_connector = get_kv_connector(self.vllm_config, self.kv_cache_config,
                                                 self.get_kv_caches_4D(kv_caches), output_copy_stream)

        # TODO: check if this one is needed; for now seems that not
        # if has_mamba:
        #     self._update_hybrid_attention_mamba_layout(kv_caches)

        htorch.hpu.synchronize()

    def may_add_encoder_only_layers_to_kv_cache_config(self) -> None:
        """
        Add encoder-only layers to the KV cache config.
        """
        block_size = self.vllm_config.cache_config.block_size
        encoder_only_attn_specs: dict[AttentionSpec, list[str]] = collections.defaultdict(list)
        attn_layers = get_layers_from_vllm_config(self.vllm_config, Attention)
        for layer_name, attn_module in attn_layers.items():
            if attn_module.attn_type == AttentionType.ENCODER_ONLY:
                attn_spec: AttentionSpec = HPUEncoderOnlyAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=attn_module.num_kv_heads,
                    head_size=attn_module.head_size,
                    dtype=self.kv_cache_dtype,
                )
                encoder_only_attn_specs[attn_spec].append(layer_name)
                self.runner_only_attn_layers.add(layer_name)
        if len(encoder_only_attn_specs) > 0:
            assert len(encoder_only_attn_specs) == 1, ("Only support one encoder-only attention spec now")
            spec, layer_names = encoder_only_attn_specs.popitem()
            # Runner-only group, never seen by the scheduler; any manager works.
            self.kv_cache_config.kv_cache_groups.append(
                KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)
                                          for name in layer_names}))
            self.is_encoder_only_attn = True

    def may_reinitialize_input_batch(self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        `[self.cache_config.block_size]`. This usually happens when there
        are multiple KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        """
        groups = [g for g in kv_cache_config.kv_cache_groups if not _is_encoder_only_group(g)]
        block_sizes = [g.block_size for g in groups]
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        # With speculative decoding, Mamba2 groups hold 1 + num_speculative_tokens
        # state blocks per request (one per speculative position), so their row
        # width comes from the group's manager rather than from the sequence length.
        max_num_blocks_per_req = [
            g.max_num_blocks_per_req(self.vllm_config, max_model_len) if
            (self._mamba_spec_decode and is_mamba_group(g)) else cdiv(max_model_len, g.block_size) for g in groups
        ]
        # Only these tables have the speculative state columns; the state index
        # lookups of speculative decoding read no others (prepare_mamba_state_idxs).
        self._mamba_spec_group_ids = frozenset(i for i, g in enumerate(groups)
                                               if self._mamba_spec_decode and is_mamba_group(g))

        if block_sizes != [self.cache_config.block_size] or kernel_block_sizes != [self.cache_config.block_size]:
            assert self.vllm_config.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details.")
            self.input_batch = InputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                kernel_block_sizes=kernel_block_sizes,
                is_spec_decode=bool(self.vllm_config.speculative_config),
                logitsprocs=self.input_batch.logitsprocs,
                is_pooling_model=self.is_pooling_model,
                max_num_blocks_per_req=max_num_blocks_per_req,
                **self._thinking_budget_args(),
            )

    def get_kv_caches_4D(self, kv_caches) -> dict[str, torch.Tensor]:
        kv_caches_4D: dict[str, torch.Tensor] = {}
        expected_num_blocks = self.kv_cache_config.num_blocks
        for layer_name, cache_or_cachelist in kv_caches.items():
            kv_cache_per_layer = []
            for cache in cache_or_cachelist:
                if cache is None or not isinstance(cache, torch.Tensor):
                    continue

                # HPU KV cache is allocated as flattened slots and includes one
                # extra dummy/pad block at the end. NIXL expects real blocks only.
                cache_4d = cache.view(-1, self.block_size, *cache.shape[1:])
                if cache_4d.shape[0] == expected_num_blocks + 1:
                    cache_4d = cache_4d[:expected_num_blocks]

                kv_cache_per_layer.append(cache_4d)
                #NOTE(Chendi): Do not remove, call torch data_ptr to record physical address
                cache.data_ptr()
            kv_caches_4D[layer_name] = TensorTuple(tuple(kv_cache_per_layer)) \
                if len(kv_cache_per_layer) == 2 else kv_cache_per_layer[0]
        return kv_caches_4D

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        model = self.get_model()
        supported_tasks = list[GenerationTask]()

        if is_text_generation_model(model):
            supported_tasks.append("generate")

        if supports_transcription(model):
            if model.supports_transcription_only:
                return ["transcription"]

            supported_tasks.append("transcription")

        return supported_tasks

    def get_supported_pooling_tasks(self) -> list[PoolingTask]:
        model = self.get_model()
        if not is_pooling_model(model):
            return []

        return list(model.pooler.get_supported_tasks())

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.get_supported_pooling_tasks())

        return tuple(tasks)

    def _get_nans_in_logits(
        self,
        logits: Optional[torch.Tensor],
    ) -> dict[str, int]:
        try:
            if logits is None:
                return {req_id: 0 for req_id in self.input_batch.req_ids}

            num_nans_in_logits = {}
            num_nans_for_index = logits.isnan().sum(dim=-1).cpu().numpy()
            for req_id in self.input_batch.req_ids:
                req_index = self.input_batch.req_id_to_index[req_id]
                num_nans_in_logits[req_id] = (int(num_nans_for_index[req_index])
                                              if num_nans_for_index is not None and req_index < logits.shape[0] else 0)
            return num_nans_in_logits
        except IndexError:
            return {}

    def update_config(self, overrides: dict[str, Any]) -> None:
        allowed_config_names = {"load_config", "model_config"}
        for config_name, config_overrides in overrides.items():
            assert config_name in allowed_config_names, \
                f"Config `{config_name}` not supported. " \
                f"Allowed configs: {allowed_config_names}"
            config = getattr(self, config_name)
            new_config = update_config(config, config_overrides)
            setattr(self, config_name, new_config)

    def reload_weights(self) -> None:
        assert getattr(self, "model", None) is not None, \
            "Cannot reload weights before model is loaded."
        model_loader = get_model_loader(self.load_config)
        logger.info("Reloading weights inplace...")
        model_loader.load_weights(self.model, model_config=self.model_config)
        torch.hpu.synchronize()

    def _record_draft_token_ids(self, draft_token_ids: Optional[Union[list[list[int]], torch.Tensor]]) -> None:
        """Keep a step's drafts for take_draft_token_ids and, with async scheduling, for the next step's inputs.

        take_draft_token_ids hands the drafts to the scheduler and clears them.
        With async structured output the engine takes them after the next
        step's execute_model, to build its grammar bitmask, while this runner
        builds that step's inputs only in sample_tokens, after the take. So
        _scatter_async_spec_input_ids reads its own reference, which the take
        leaves in place.
        """
        self._draft_token_ids = draft_token_ids
        self._draft_token_req_ids = list(self.input_batch.req_ids)
        self._async_spec_draft_token_ids = (draft_token_ids if self.use_async_spec_decode
                                            and isinstance(draft_token_ids, torch.Tensor) else None)

    def take_draft_token_ids(self) -> Optional[DraftTokenIds]:
        if self._draft_token_ids is None:
            return None
        # The rows follow the batch of the step that proposed them. With async
        # scheduling the engine takes them for a structured output step only
        # after the next step's execute_model, whose batch can differ.
        req_ids = self._draft_token_req_ids if self._draft_token_req_ids is not None else self.input_batch.req_ids
        if isinstance(self._draft_token_ids, torch.Tensor):
            draft_token_ids = self._draft_token_ids.tolist()
        else:
            draft_token_ids = self._draft_token_ids
        self._draft_token_ids = None
        self._draft_token_req_ids = None
        return DraftTokenIds(req_ids, draft_token_ids)

    def propose_draft_token_ids(
        self,
        scheduler_output: "SchedulerOutput",
        sampled_token_ids: list[list[int]],
        sampling_metadata: SamplingMetadata,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor,
        aux_hidden_states: Optional[torch.Tensor],
        prefill_sampled_token_ids_tensor: Optional[torch.Tensor] = None,
        decode_sampled_token_ids_tensor: Optional[torch.Tensor] = None,
        hidden_states_prefills: Optional[list[torch.Tensor]] = None,
        sample_hidden_states_prefills: Optional[list[torch.Tensor]] = None,
        aux_hidden_states_prefills: Optional[list[torch.Tensor]] = None,
        num_decodes: Optional[int] = None,
        prefill_data: Optional[PrefillInputData] = None,
        decode_data: Optional[DecodeInputData] = None,
    ) -> Union[list[list[int]], torch.Tensor]:
        if self.speculative_config.method == "ngram":
            assert isinstance(self.drafter, NgramProposer)
            draft_token_ids = self.propose_ngram_draft_token_ids(sampled_token_ids)
        elif uses_eagle_proposer(self.speculative_config):
            assert isinstance(self.drafter, EagleProposer)

            draft_token_ids = None
            if decode_data is not None:
                assert num_decodes is not None
                draft_token_ids = self.propose_eagle_decode(
                    decode_sampled_token_ids_tensor,
                    hidden_states,
                    aux_hidden_states,
                    num_decodes,
                    decode_data,
                )
            # handle prefill
            if prefill_data is not None:
                assert hidden_states_prefills is not None
                assert num_decodes is not None
                # Every prefill batch runs the drafter, also the chunks that do
                # not finish their prompt: the drafter's own KV must cover every
                # prompt position, or its later drafts attend over a gap. Each
                # batch returns one draft row per request, which keeps the rows
                # aligned with the req_ids of take_draft_token_ids; the
                # scheduler drops the rows of requests still in prefill.
                draft_token_ids_prefill = []
                prefill_batch_start_idx = num_decodes
                # Tokens sampled for the requests in each batch's
                # logits_requests, in batch order.
                sampled_token_ids = (torch.cat([t.view(-1) for t in prefill_sampled_token_ids_tensor])
                                     if prefill_sampled_token_ids_tensor else None)
                num_sampled = 0
                for idx, (req_ids, _, token_ids, position_ids, attn_metadata, _,
                          logits_requests) in enumerate(zip(*shallow_tuple(prefill_data))):
                    batch_sampled_token_ids = None
                    if logits_requests and sampled_token_ids is not None:
                        batch_sampled_token_ids = sampled_token_ids[num_sampled:num_sampled + len(logits_requests)]
                        num_sampled += len(logits_requests)
                    _draft_token_ids = self.propose_eagle_prefill(
                        hidden_states_prefills,
                        aux_hidden_states_prefills,
                        idx,
                        req_ids,
                        [scheduler_output.num_scheduled_tokens[req_id] for req_id in req_ids],
                        token_ids,
                        position_ids,
                        attn_metadata,
                        prefill_batch_start_idx,
                        logits_requests,
                        batch_sampled_token_ids,
                    )
                    draft_token_ids_prefill.append(_draft_token_ids)
                    prefill_batch_start_idx += len(req_ids)

                if draft_token_ids_prefill:
                    draft_token_ids = torch.cat(
                        ([] if draft_token_ids is None else [draft_token_ids]) + draft_token_ids_prefill, dim=0)

            # Early exit if there is only one draft token to be generated.
            # [batch_size, 1]

            if self.speculative_config.num_speculative_tokens == 1 and draft_token_ids is not None:
                return draft_token_ids.view(-1, 1)  # type: ignore

        return draft_token_ids

    def propose_eagle_decode(
        self,
        # [padded_batch_size, max_num_draft_tokens + 1] rejection sampler output
        decode_sampled_token_ids_tensor: torch.Tensor,
        hidden_states: torch.Tensor,
        aux_hidden_states: Optional[torch.Tensor],
        num_decodes: int,
        decode_data: DecodeInputData,
    ):
        if decode_data.spec_decode_metadata is None:
            # No sequence scheduled any spec decode tokens
            # This happens at the end of decoding so no need more draft tokens
            # Return dummy draft tokens (as there may be prefill sequences in the same request)
            return torch.zeros(num_decodes,
                               self.speculative_config.num_speculative_tokens,
                               dtype=torch.int64,
                               device=self.device)

        assert decode_data.position_ids is not None

        # The input batch block table include both decodes and prefills
        # Decodes are the first num_decodes requests.
        # Prefill are the next num_reqs - num_decodes requests.
        # Note: sampled_token_ids includes both decode and prefill sampled tokens
        block_table_cpu_tensor = self.input_batch.block_table[0].get_cpu_tensor()
        decode_block_table = block_table_cpu_tensor[:num_decodes]

        common_attn_metadata = decode_data.attn_metadata
        common_attn_metadata, hidden_states_indices, last_token_indices = \
            self.drafter.prepare_inputs(common_attn_metadata,
                                        decode_data.spec_decode_metadata,
                                        decode_sampled_token_ids_tensor)

        target_token_ids = decode_sampled_token_ids_tensor.reshape(-1, 1)[hidden_states_indices]
        target_positions = decode_data.position_ids[hidden_states_indices]

        if self.use_aux_hidden_state_outputs and \
                aux_hidden_states is not None:
            target_hidden_states = torch.cat([h[hidden_states_indices] for h in aux_hidden_states], dim=-1)
        else:
            target_hidden_states = hidden_states[hidden_states_indices]

        if target_hidden_states.dim() == 2:
            target_hidden_states = target_hidden_states.unsqueeze(1)
        draft_token_ids = self.drafter.propose(target_token_ids, target_positions, target_hidden_states,
                                               last_token_indices, common_attn_metadata, decode_block_table, self)

        draft_token_ids = draft_token_ids[:num_decodes]
        return draft_token_ids

    def _prefill_draft_last_tokens(self, req_ids: list[str], query_lens: list[int],
                                   seq_len: int) -> tuple[list[int], list[int], list[bool]]:
        """Last scheduled token of every request in a prefill batch.

        Returns its index in the flattened [batch, seq_len] batch, the token
        that follows it, and whether the chunk finishes the prompt. That token
        is the first one of the request's next chunk, or the token just
        sampled if the chunk finishes the prompt. The host has the latter only
        with synchronous scheduling (0 when it does not know the token).
        """
        last_token_indices = []
        next_token_ids = []
        finishes_prompt = []
        offset = 0
        for req_id, query_len in zip(req_ids, query_lens):
            last_token_indices.append(offset + query_len - 1)
            req_idx = self.input_batch.req_id_to_index.get(req_id)
            next_token_id = 0
            finishes = False
            if req_idx is not None:
                next_pos = int(self.input_batch.num_computed_tokens_cpu[req_idx]) + query_len
                finishes = next_pos >= self.input_batch.num_prompt_tokens[req_idx]
                if next_pos < self.input_batch.num_tokens_no_spec[req_idx]:
                    next_token_id = int(self.input_batch.token_ids_cpu[req_idx, next_pos])
            next_token_ids.append(next_token_id)
            finishes_prompt.append(bool(finishes))
            # Same layout as the prefill logits indices.
            offset += query_len if self.use_merged_prefill else seq_len
        return last_token_indices, next_token_ids, finishes_prompt

    @staticmethod
    def _shift_prefill_token_ids(token_ids: torch.Tensor, last_token_indices: torch.Tensor,
                                 next_token_ids: torch.Tensor) -> torch.Tensor:
        """Drafter input ids of a prefill batch: token i + 1 at position i.

        Follows the GPU runner: the tokens shift one to the left, and each
        request's last scheduled position (an index into the flattened batch)
        gets the token that follows it.
        """
        target_token_ids = token_ids.clone()
        target_token_ids[..., :-1] = token_ids[..., 1:]
        target_token_ids.view(-1).index_copy_(0, last_token_indices, next_token_ids)
        return target_token_ids

    def propose_eagle_prefill(
        self,
        hidden_states_prefills: list[torch.Tensor],
        aux_hidden_states_prefills: Optional[list[torch.Tensor]],
        idx,
        req_ids,
        # Scheduled tokens per request (host ints)
        query_lens,
        token_ids,
        position_ids,
        attn_metadata,
        # The sequence start index of this prefill batch
        batch_start_idx,
        # Requests of the batch that sampled a token, and those tokens
        logits_requests=(),
        sampled_token_ids: Optional[torch.Tensor] = None,
    ):
        """Run the drafter over one prefill batch; one draft row per request."""
        # The input batch block table include both decodes and prefills
        # Decodes are the first num_decodes requests.
        # Prefill are the next num_reqs - num_decodes requests and divide into batches
        block_table_cpu_tensor = self.input_batch.block_table[0].get_cpu_tensor()
        prefill_batch_block_table = block_table_cpu_tensor[batch_start_idx:batch_start_idx + len(req_ids)]

        hidden_states = hidden_states_prefills[idx]
        if self.use_aux_hidden_state_outputs:
            assert aux_hidden_states_prefills is not None
            aux_hidden_states = aux_hidden_states_prefills[idx]
            target_hidden_states = torch.cat(aux_hidden_states, dim=-1)
        else:
            target_hidden_states = hidden_states

        # The drafter sees token i + 1 together with the target's hidden state
        # of token i.
        last_token_index_list, next_token_id_list, finishes_prompt = self._prefill_draft_last_tokens(
            req_ids, query_lens, token_ids.shape[-1])
        last_token_indices = async_h2d_copy(last_token_index_list, dtype=torch.long, device=self.device)
        next_token_ids = async_h2d_copy(next_token_id_list, dtype=token_ids.dtype, device=self.device)
        # A chunk that finishes its prompt continues with the token it sampled,
        # which async scheduling only has on the device.
        finishing_rows = [
            row for row, req_id in enumerate(req_ids) if finishes_prompt[row] and req_id in logits_requests
        ]
        if finishing_rows and sampled_token_ids is not None:
            logits_requests = list(logits_requests)
            sampled_rows = [logits_requests.index(req_ids[row]) for row in finishing_rows]
            next_token_ids.index_copy_(
                0, async_h2d_copy(finishing_rows, dtype=torch.long, device=self.device),
                sampled_token_ids.index_select(0, async_h2d_copy(sampled_rows, dtype=torch.long,
                                                                 device=self.device)).to(next_token_ids.dtype))
        target_token_ids = self._shift_prefill_token_ids(token_ids, last_token_indices, next_token_ids)
        if target_token_ids.dim() == 1:
            target_token_ids = target_token_ids.unsqueeze(0)
        if target_hidden_states.dim() == 2:
            target_hidden_states = target_hidden_states.unsqueeze(0)
        _draft_token_ids = self.drafter.propose(target_token_ids, position_ids, target_hidden_states,
                                                last_token_indices, attn_metadata, prefill_batch_block_table, self)
        return _draft_token_ids

    def propose_ngram_draft_token_ids(
        self,
        sampled_token_ids: list[list[int]],
    ) -> list[list[int]]:
        # vLLM PR #32374 (Dynamic SD) added a leading num_speculative_tokens
        # positional arg to NgramProposer.propose(). Pass the statically
        # configured count to match the new signature.
        num_speculative_tokens = self.speculative_config.num_speculative_tokens
        # The drafter keeps max_num_seqs rows of results, but the warmup batch grows to the largest decode bucket,
        # which can be larger. Its numba kernel does not check bounds, so grow the rows before it writes past them.
        drafter = self.drafter
        num_rows = len(sampled_token_ids)
        if num_rows > drafter.valid_ngram_num_drafts.shape[0]:
            drafter.valid_ngram_draft = np.zeros((num_rows, drafter.k), dtype=np.int32)
            drafter.valid_ngram_num_drafts = np.zeros(num_rows, dtype=np.int32)
        draft_token_ids = self.drafter.propose(
            num_speculative_tokens,
            sampled_token_ids,
            self.input_batch.num_tokens_no_spec,
            self.input_batch.token_ids_cpu,
        )
        # swipe draft_token_ids_native replacing [] to [-1]
        for i in range(len(draft_token_ids)):
            if len(draft_token_ids[i]) == 0:
                draft_token_ids[i] = [-1]
        return draft_token_ids


# --- Helper Functions ---
def get_shape(data):
    """Recursively finds the shape of a nested tuple or list."""
    if isinstance(data, torch.Tensor):
        return data.shape

    if not isinstance(data, (list, tuple)):
        return ()  # End of a non-tensor branch

    if not data:
        return (0, )

    first_dim = len(data)
    sub_shape = get_shape(data[0])

    for item in data[1:]:
        if get_shape(item) != sub_shape:
            raise ValueError("Inconsistent dimensions: The structure is ragged.")

    return (first_dim, ) + sub_shape


def _find_tensors_and_validate(data, attr_name):
    """
    A generic helper to find all tensors and validate a specific attribute
    (like 'device' or 'dtype') ensuring they are all the same.
    """
    found_attr = None

    def find_tensors(nested_data):
        if isinstance(nested_data, torch.Tensor):
            yield nested_data
        elif isinstance(nested_data, (list, tuple)):
            for item in nested_data:
                yield from find_tensors(item)

    tensor_iterator = find_tensors(data)

    try:
        first_tensor = next(tensor_iterator)
        found_attr = getattr(first_tensor, attr_name)
    except StopIteration:
        return None  # No tensors found

    for tensor in tensor_iterator:
        current_attr = getattr(tensor, attr_name)
        if current_attr != found_attr:
            raise ValueError(f"Inconsistent {attr_name}: Found tensors with both '{found_attr}' and '{current_attr}'.")

    return found_attr


class TensorTuple(tuple):
    """
    A tuple subclass designed to hold nested torch.Tensors, providing
    .shape and .device properties.

    It ensures that the nested structure is not ragged and that all
    contained tensors reside on the same device.
    """

    _shape: tuple[int, ...]
    _device: Optional[torch.device]
    _dtype: Optional[torch.dtype]

    def __new__(cls, iterable):
        # First, we create the actual tuple object instance
        instance = super().__new__(cls, iterable)

        # Now, compute and attach the custom properties.
        # This is done here because tuples are immutable.
        # We store them with a leading underscore.
        instance._shape = get_shape(instance)
        instance._device = _find_tensors_and_validate(instance, 'device')
        instance._dtype = _find_tensors_and_validate(instance, 'dtype')

        return instance

    @property
    def shape(self):
        """Returns the shape of the nested tuple structure."""
        return self._shape

    @property
    def device(self):
        """
        Returns the torch.device of the tensors within the tuple.
        Returns None if no tensors are present.
        """
        return self._device

    @property
    def dtype(self):
        """Returns the torch.dtype of the tensors within the tuple."""
        return self._dtype

    def _first_tensor(self) -> torch.Tensor:
        """Return the first contained torch.Tensor.

        Raises:
            ValueError: If the tuple holds no tensors.
        """
        for item in self:
            if isinstance(item, torch.Tensor):
                return item
        raise ValueError("TensorTuple contains no torch.Tensor")

    def untyped_storage(self):
        """Delegate to the first contained tensor's untyped storage.

        Upstream NIXL ``register_kv_caches`` (vLLM #44577) probes each cache
        value with ``untyped_storage()``/``data_ptr()`` to detect DSv4-style
        packed allocations. HPU returns a :class:`TensorTuple` of (K, V) per
        layer; each layer is independently allocated, so exposing the first
        tensor's storage yields distinct per-layer storage pointers and makes
        the packed-path detection fall through to regular registration.
        """
        return self._first_tensor().untyped_storage()

    def data_ptr(self) -> int:
        """Delegate to the first contained tensor's data pointer.

        See :meth:`untyped_storage` for why this is needed.
        """
        return self._first_tensor().data_ptr()


class HPUAttentionMetadataProcessor:
    """
    Processor class for post-processing HPU attention metadata.

    This class takes already-built attention metadata and augments it with
    additional tensors such as attention bias masks and block mappings that
    are required for efficient attention computation on HPU. It does NOT build
    the metadata from scratch - it post-processes existing metadata structures.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
    ):
        """
        Initialize the attention metadata processor.
        """
        self.prefill_use_fusedsdpa = get_config().prompt_attn_impl == 'fsdpa_impl'
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self.dtype = vllm_config.model_config.dtype
        self.sliding_window = vllm_config.model_config.get_sliding_window()
        self.interleaved_sliding_window = (is_interleaved(vllm_config.model_config.hf_text_config)
                                           and self.sliding_window)

        if self.sliding_window:
            self.use_window_sdpa = with_default(get_config().PT_HPU_SDPA_QKV_SLICE_MODE_FWD, False)
            #os.getenv("PT_HPU_SDPA_QKV_SLICE_MODE_FWD", "false").strip().lower() in ("1", "true")
            self.slice_size = int(with_default(get_config().PT_HPU_SDPA_BC_FACTOR, "1024"))
            # int(os.getenv("PT_HPU_SDPA_BC_FACTOR", "1024"))
            try:
                self.slice_thld = int(os.environ.get('VLLM_FUSEDSDPA_SLIDE_THLD', '8192'))
            except ValueError:
                logger.warning("Invalid VLLM_FUSEDSDPA_SLIDE_THLD value, using default 8192")
                self.slice_thld = 8192

    def _set_attn_bias(self, attn_metadata: HPUAttentionMetadataV1, batch_size: int, seq_len: int, device: torch.device,
                       dtype: torch.dtype) -> HPUAttentionMetadataV1:
        """
        Set attention bias for prompt phase.

        Creates causal attention masks with proper handling of padding and context.

        Args:
            attn_metadata: Input attention metadata
            batch_size: Batch size
            seq_len: Sequence length
            device: Device to create tensors on
            dtype: Data type for the bias tensor

        Returns:
            Updated attention metadata with attn_bias set
        """
        if (attn_metadata is None or (self.prefill_use_fusedsdpa and attn_metadata.block_list is None)
                or not attn_metadata.is_prompt):
            return attn_metadata

        if attn_metadata.attn_bias is not None:
            return attn_metadata

        prefill_metadata = attn_metadata

        seq_lens_t = prefill_metadata.seq_lens_tensor
        assert seq_lens_t is not None, "seq_lens_tensor is required to build attn_bias"
        context_lens_t = prefill_metadata.context_lens_tensor
        assert context_lens_t is not None, "context_lens_tensor is required to build attn_bias"

        block_list = attn_metadata.block_list
        max_context_len = (block_list.size(-1) // batch_size if block_list is not None else 0)
        block_size = getattr(prefill_metadata, "block_size", self.block_size)
        max_context_len = max_context_len * block_size
        past_mask = torch.arange(0, max_context_len, dtype=torch.int32, device=device)
        past_mask = (past_mask.view(1, -1).expand(batch_size, -1).ge(context_lens_t.view(-1, 1)).view(
            batch_size, 1, -1).expand(batch_size, seq_len, -1).view(batch_size, 1, seq_len, -1))

        len_mask = (torch.arange(0, seq_len, device=device, dtype=torch.int32).view(1, seq_len).ge(
            seq_lens_t.unsqueeze(-1)).view(batch_size, 1, 1, seq_len))
        causal_mask = torch.triu(torch.ones((batch_size, 1, seq_len, seq_len), device=device, dtype=torch.bool),
                                 diagonal=1)
        mask = causal_mask.logical_or(len_mask)
        mask = torch.concat((past_mask, mask), dim=-1)
        attn_bias = (torch.zeros_like(mask, dtype=dtype).masked_fill_(mask, -math.inf))
        attn_metadata = custom_tuple_replace(prefill_metadata, "TrimmedAttentionMetadata", attn_bias=attn_bias)
        return attn_metadata

    def _mm_bidirectional_block(self, image_seg_ids: torch.Tensor, batch_size: int, seq_len: int, window_size: int,
                                shift: int, device: torch.device) -> torch.Tensor:
        """Boolean [batch, 1, seq_len, seq_len] term the Gemma4 image mask adds.

        Upstream's compute_kv_seq_mask with MM_PREFIX_CLAMP_SW keeps
        ``(causal AND sw_left) OR (mm_block AND sw_left)``; this is the second
        disjunct. ``sw_left`` is one-sided ((i - j) < window_size), so forward
        attention within an image is unrestricted while reaching back past the
        window is clamped.
        """
        sw_left = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
                             diagonal=shift - window_size + 1).view(1, 1, seq_len, seq_len)
        seg_q = image_seg_ids.view(batch_size, 1, seq_len, 1)
        seg_k = image_seg_ids.view(batch_size, 1, 1, seq_len)
        return (seg_q > 0) & (seg_q == seg_k) & sw_left

    def _set_attn_bias_for_sliding_window(self, attn_metadata: HPUAttentionMetadataV1, batch_size: int, seq_len: int,
                                          window_size: int, device: torch.device,
                                          dtype: torch.dtype) -> HPUAttentionMetadataV1:
        """
        Set attention bias for sliding window attention in prompt phase.

        Args:
            attn_metadata: Input attention metadata
            batch_size: Batch size
            seq_len: Sequence length
            window_size: Sliding window size
            device: Device to create tensors on
            dtype: Data type for the bias tensor

        Returns:
            Updated attention metadata with window_attn_bias set
        """
        if (attn_metadata is None or not attn_metadata.is_prompt):
            return attn_metadata

        prefill_metadata = attn_metadata
        shift = 0

        image_seg_ids = getattr(attn_metadata, 'image_seg_ids', None)

        # FusedSDPA with window_size is only supported when the seq_len is multiple of the slice_size
        if self.prefill_use_fusedsdpa and self.use_window_sdpa and \
            seq_len >= self.slice_thld and self.slice_size != 0 and \
            seq_len % self.slice_size == 0 and attn_metadata.block_list is None and \
            image_seg_ids is None:
            # no need to set sliding window mask, just use built-in window-sdpa.
            # An image mask must fall through: built-in windowing cannot express
            # the bidirectional block, so it has to be baked into a bias.
            return attn_metadata

        if self.prefill_use_fusedsdpa and attn_metadata.block_list is not None:
            context_lens_t = prefill_metadata.context_lens_tensor
            assert context_lens_t is not None, "context_lens_tensor is required to build attn_bias"

            window_block_list = getattr(attn_metadata, 'window_block_list', None)
            block_list_for_mask = window_block_list if window_block_list is not None \
                else attn_metadata.block_list
            max_context_len = (block_list_for_mask.size(-1) // batch_size if block_list_for_mask is not None else 0)
            block_size = getattr(prefill_metadata, "block_size", self.block_size)
            max_context_len = max_context_len * block_size

            # Masks are [batch, 1, query, context]: a cached prefill can be padded to several rows
            # (data parallel padding, prompt batch size buckets above 1).
            if window_block_list is not None:
                # Re-anchor ctx_len to the block-aligned gather frame so a
                # non-block-aligned ctx_len doesn't misalign the sliding-window mask.
                round_up_ctx = ((context_lens_t + block_size - 1) // block_size) * block_size
                frame_base = torch.clamp(round_up_ctx - max_context_len, min=0)
                context_lens_trimmed = context_lens_t - frame_base
                invalid_lens_t = (context_lens_trimmed.view(-1, 1) - window_size +
                                  torch.arange(seq_len, device=device).view(1, -1) - 1)
                past_indices = torch.arange(max_context_len, device=device).view(1, 1, -1)
                past_mask = ((past_indices > invalid_lens_t.unsqueeze(-1)) &
                             (past_indices < context_lens_trimmed.view(-1, 1, 1))).unsqueeze(1)
            else:
                # Full block list: use absolute coordinate frame with window lower bound
                invalid_lens_t = (context_lens_t.view(-1, 1) - window_size +
                                  torch.arange(seq_len, device=device).view(1, -1) - 1)
                past_indices = torch.arange(max_context_len, device=device).view(1, 1, -1)
                past_mask = ((past_indices > invalid_lens_t.unsqueeze(-1)) &
                             (past_indices < context_lens_t.view(-1, 1, 1))).unsqueeze(1)

            # Create boolean sliding window mask
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=shift)
            causal_mask = torch.triu(causal_mask, diagonal=shift - window_size + 1)
            causal_mask = causal_mask.view(1, 1, seq_len, seq_len).expand(batch_size, -1, -1, -1)

            if image_seg_ids is not None:
                # The bidirectional term only ever opens forward pairs (j > i),
                # and for a query in this chunk every such key is also in this
                # chunk, so it never has to reach into the context columns:
                # past_mask is by construction strictly backward (j < i) and
                # already permitted by causal. Correct for chunk 2..N and for a
                # prefix-cache hit landing mid-image.
                causal_mask = causal_mask | self._mm_bidirectional_block(image_seg_ids, batch_size, seq_len,
                                                                         window_size, shift, device)

            # TODO: Investigate further - Removing Padding cause accuracy issue
            # seq_lens_t = prefill_metadata.seq_lens_tensor
            # len_mask = (torch.arange(0, seq_len, device=device, dtype=torch.int32).view(1, seq_len).lt(
            #     seq_lens_t.unsqueeze(-1)).view(batch_size, 1, 1, seq_len))
            # causal_mask = causal_mask.logical_and(len_mask)

            mask = torch.concat((past_mask, causal_mask), dim=-1)
            attn_bias = torch.where(mask, torch.tensor(0.0, dtype=dtype, device=device),
                                    torch.tensor(float('-inf'), dtype=dtype, device=device))
        elif image_seg_ids is None:
            # CAUSAL MASK without removing padding (CAUSAL+sliding window)
            # removing padding cause accuracy issue for images input
            tensor = torch.full((batch_size, 1, seq_len, seq_len), device=device, dtype=dtype, fill_value=1)
            mask = torch.tril(tensor, diagonal=shift)
            mask = torch.triu(mask, diagonal=shift - window_size + 1)
            attn_bias = torch.log(mask)
        else:
            # Gemma4 bidirectional image mask on a fresh prefill.
            # Full-attn layers stay pure causal.
            ones = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)
            window_causal = (torch.tril(ones, diagonal=shift)
                             & torch.triu(ones, diagonal=shift - window_size + 1)).view(1, 1, seq_len, seq_len)
            allowed = window_causal | self._mm_bidirectional_block(image_seg_ids, batch_size, seq_len, window_size,
                                                                   shift, device)
            attn_bias = torch.where(allowed, torch.tensor(0.0, dtype=dtype, device=device),
                                    torch.tensor(float('-inf'), dtype=dtype, device=device))

        attn_metadata = custom_tuple_replace(prefill_metadata, "TrimmedAttentionMetadata", window_attn_bias=attn_bias)
        return attn_metadata

    def _set_attn_bias_for_chunked_attention(self, attn_metadata: HPUAttentionMetadataV1, batch_size: int, seq_len: int,
                                             chunk_size: int, device: torch.device,
                                             dtype: torch.dtype) -> HPUAttentionMetadataV1:
        """Set attention bias for chunked attention.

        Args:
            attn_metadata (HPUAttentionMetadataV1): The attention metadata.
            batch_size (int): The batch size.
            seq_len (int): The sequence length.
            chunk_size (int): The chunk size.
            device (torch.device): The device to use.
            dtype (torch.dtype): The data type.

        Returns:
            HPUAttentionMetadataV1: The updated attention metadata.
        """

        if (attn_metadata is None or not attn_metadata.is_prompt):
            return attn_metadata

        prefill_metadata = attn_metadata
        shift = 0

        if self.prefill_use_fusedsdpa and attn_metadata.block_list is not None:

            context_lens_t = prefill_metadata.context_lens_tensor
            assert context_lens_t is not None
            block_list = prefill_metadata.block_list
            max_context_len = (block_list.size(-1) // batch_size if block_list is not None else 0)
            block_size = getattr(prefill_metadata, "block_size", self.block_size)
            max_context_len = max_context_len * block_size
            query_positions = torch.arange(seq_len, device=device)
            total_token_positions = context_lens_t.unsqueeze(-1) + query_positions.unsqueeze(0)
            which_chunk = (total_token_positions // chunk_size)
            chunk_start_positions = which_chunk * chunk_size
            invalid_lens_t = chunk_start_positions - 1

            past_indices = torch.arange(max_context_len, device=device)
            past_mask = (
                (past_indices.unsqueeze(0).unsqueeze(0) > invalid_lens_t.unsqueeze(-1)) &
                (past_indices.unsqueeze(0).unsqueeze(0) < context_lens_t.unsqueeze(-1).unsqueeze(-1))).unsqueeze(1)

            causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=shift)
            query_chunk_ids = which_chunk[0]
            same_chunk_mask = query_chunk_ids.unsqueeze(0) == query_chunk_ids.unsqueeze(1)

            causal_mask = causal_mask & same_chunk_mask
            causal_mask = causal_mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)

            mask = torch.concat((past_mask, causal_mask), dim=-1)
            attn_bias = torch.where(mask, torch.tensor(0.0, dtype=dtype, device=device),
                                    torch.tensor(float('-inf'), dtype=dtype, device=device))
        else:
            tensor = torch.full((batch_size, 1, seq_len, seq_len), device=device, dtype=dtype, fill_value=1)
            mask = torch.tril(tensor, diagonal=shift)
            idx = torch.arange(seq_len, device=device)
            chunk_id = idx // chunk_size
            same_chunk = chunk_id.unsqueeze(0) == chunk_id.unsqueeze(1)
            same_chunk = same_chunk.unsqueeze(0).unsqueeze(0)
            mask = torch.where(same_chunk, mask, torch.tensor(0.0, dtype=dtype, device=device))
            attn_bias = torch.log(mask)

        attn_metadata = custom_tuple_replace(prefill_metadata, "TrimmedAttentionMetadata", chunked_attn_bias=attn_bias)
        return attn_metadata

    def _set_block_mapping(self,
                           metadata: HPUAttentionMetadataV1,
                           batch_size: int,
                           device: torch.device,
                           dtype: torch.dtype,
                           is_window_block: bool = False,
                           update_for_chunked_attention: bool = False) -> HPUAttentionMetadataV1:
        """
        Set block mapping for decode phase.

        Creates block mapping and attention bias for paged attention during decode.

        Args:
            metadata: Input attention metadata
            batch_size: Batch size
            device: Device to create tensors on
            dtype: Data type for tensors
            is_window_block: Whether this is for window blocks
            update_for_chunked_attention: Whether to update for chunked attention

        Returns:
            Updated attention metadata with block_mapping and attn_bias set
        """
        if is_window_block:
            block_usage = metadata.window_block_usage
            block_groups = metadata.window_block_groups
        elif update_for_chunked_attention:
            block_usage = metadata.chunked_block_usage
            block_groups = metadata.chunked_block_groups
        else:
            block_usage = metadata.block_usage
            block_groups = metadata.block_groups

        block_size = getattr(metadata, "block_size", self.block_size)
        mask = torch.arange(0, block_size, device=device, dtype=torch.int32).unsqueeze(0)
        mask = mask >= block_usage.unsqueeze(-1)
        attn_bias = (torch.zeros_like(mask, dtype=dtype).masked_fill_(mask, -math.inf))

        if not is_fake_hpu():
            block_mapping = torch.nn.functional.one_hot(block_groups, num_classes=batch_size)
        else:
            # Unfortunately one_hot on CPU
            # doesn't handle out of bounds classes so we need to convert
            # all negative values to 0 (block_mapping) or bs (block_groups)
            block_groups = block_groups.to(torch.long)
            block_mapping = torch.nn.functional.relu(block_groups)
            block_mapping = torch.nn.functional.one_hot(block_mapping, num_classes=batch_size)
            oob_values = block_groups.lt(0)
            block_mapping.masked_fill_(oob_values.unsqueeze(-1), 0)
            block_groups.masked_fill_(oob_values, batch_size)
            if is_window_block:
                metadata = custom_tuple_replace(metadata, "TrimmedAttentionMetadata", window_block_groups=block_groups)
            else:
                metadata = custom_tuple_replace(metadata, "TrimmedAttentionMetadata", block_groups=block_groups)
        block_mapping = block_mapping.to(dtype)
        if is_window_block:
            metadata = custom_tuple_replace(metadata,
                                            "TrimmedAttentionMetadata",
                                            window_block_mapping=block_mapping,
                                            window_attn_bias=attn_bias)
        elif update_for_chunked_attention:
            metadata = custom_tuple_replace(metadata,
                                            "TrimmedAttentionMetadata",
                                            chunked_block_mapping=block_mapping,
                                            chunked_attn_bias=attn_bias)
        else:
            metadata = custom_tuple_replace(metadata,
                                            "TrimmedAttentionMetadata",
                                            block_mapping=block_mapping,
                                            attn_bias=attn_bias)
        return metadata

    def process_metadata(self,
                         attn_metadata: HPUAttentionMetadataV1,
                         batch_size: int,
                         seq_len: int,
                         device: torch.device,
                         dtype: torch.dtype,
                         model_has_chunked_attention: bool = False) -> HPUAttentionMetadataV1:
        """
        Post-process attention metadata with appropriate masks and mappings.

        This is the main entry point for processing attention metadata. It augments
        the metadata with attention bias masks (for prompt phase) or block mappings
        (for decode phase), with support for sliding window attention.

        Args:
            attn_metadata: Input attention metadata (already built)
            batch_size: Batch size
            seq_len: Sequence length (for prompt phase)
            device: Device to create tensors on
            dtype: Data type for tensors
            model_has_chunked_attention: Whether the model has chunked attention

        Returns:
            Post-processed attention metadata with additional tensors
        """
        if attn_metadata.is_prompt:
            attn_metadata = self._set_attn_bias(attn_metadata, batch_size, seq_len, device, dtype)
            # Non-interleaved SWA otherwise passes window_size to FusedSDPA, which aligns the causal mask
            # top-left: wrong once the prompt has context (APC hit, chunked prefill), so bias it here.
            # FusedSDPA only: the helper builds context columns for FusedSDPA alone.
            # Remove once FusedSDPA or upstream supports bottom-right causal alignment with window_size.
            if self.interleaved_sliding_window or (self.prefill_use_fusedsdpa and self.sliding_window
                                                   and attn_metadata.block_list is not None):
                attn_metadata = self._set_attn_bias_for_sliding_window(attn_metadata, batch_size, seq_len,
                                                                       self.sliding_window, device, dtype)
            if model_has_chunked_attention:
                attention_chunk_size = self.vllm_config.model_config.hf_config.text_config.attention_chunk_size
                attn_metadata = self._set_attn_bias_for_chunked_attention(attn_metadata, batch_size, seq_len,
                                                                          attention_chunk_size, device, dtype)
        else:
            attn_metadata = self._set_block_mapping(attn_metadata, batch_size, device, dtype)
            if model_has_chunked_attention:
                attn_metadata = self._set_block_mapping(attn_metadata,
                                                        batch_size,
                                                        device,
                                                        dtype,
                                                        update_for_chunked_attention=True)
            if self.interleaved_sliding_window:
                attn_metadata = self._set_block_mapping(attn_metadata, batch_size, device, dtype, True)
        return attn_metadata


def _apply_inc_patch():
    try:
        from neural_compressor.torch.algorithms.fp8_quant._quant_common.quant_config import (
            supported_dynamic_ops as inc_supported_dynamic_ops, )
        from neural_compressor.torch.algorithms.fp8_quant._quant_common import quant_config as inc_quant_config

        fixed_dynamic_ops = inc_supported_dynamic_ops + ["MoeMatmul"]
        inc_quant_config.supported_dynamic_ops = fixed_dynamic_ops
        logger.warning_once(f"Applied INC patch for FP8 dynamic quantization support for MoE. "
                            f"Fixed supported_dynamic_ops: {fixed_dynamic_ops}")
    except (ImportError, AttributeError):
        pass
