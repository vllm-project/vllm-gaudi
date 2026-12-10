# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HPU overrides of the NIXL connector's KV cache registration.

HPU keeps K and V of a layer in two separate tensors, handed to the connector as
a ``TensorTuple((K, V))`` of ``[B, N, H, C]`` tensors, and an MLA layer as one
``[B, N, C]`` tensor. Upstream registers one ``[B, H, N, C]`` tensor per layer, so
``register_kv_caches`` and ``initialize_host_xfer_buffer`` are replaced here.
"""
import hashlib
import inspect
import io
import textwrap
import tokenize
from collections.abc import Callable
from typing import Any

import torch
from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology, byte_view
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlBaseConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker as _upstream_worker
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import compute_nixl_compatibility_hash
from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheSpec, MLAAttentionSpec
from vllm_gaudi.platform import logger
import habana_frameworks.torch.utils.experimental as htexp

original_data_ptr = torch.Tensor.data_ptr
# NOTE(Chendi): Temp solution for HPU htexp._data_ptr
# If same tensor assigned with two Views, the htexp._data_ptr() fails on non-in-place view.
# So we record the mapping from original data_ptr to htexp._data_ptr
global_data_ptr_record = {}


def _hpu_data_ptr(tensor_self) -> int:
    """
    A temporary replacement for tensor.data_ptr().

    Checks if the tensor is on an HPU device and if host buffers are not
    in use, then calls the htexp._data_ptr utility. Otherwise, it falls
    back to the original method.
    """
    # The first `self` refers to the class instance (from the outer scope)
    # The `tensor_self` is the tensor instance on which .data_ptr() is called
    if tensor_self.device.type == "hpu":
        # return htexp._data_ptr(tensor_self)
        v_dataptr = original_data_ptr(tensor_self)
        if v_dataptr not in global_data_ptr_record:
            p_dataptr = htexp._data_ptr(tensor_self)
            global_data_ptr_record[v_dataptr] = p_dataptr
        else:
            p_dataptr = global_data_ptr_record[v_dataptr]
        return p_dataptr

    # Fallback to the original implementation for CPU tensors or host buffers
    return original_data_ptr(tensor_self)


torch.Tensor.data_ptr = _hpu_data_ptr

# Drift guard.
# The two overrides below are ports of the upstream methods at vllm 8bef9332.
# A copy cannot notice when upstream changes, so compare a canonical token
# digest of each live upstream method with its baseline at import and warn on a
# mismatch. Warn only: this module is imported for every HPU worker, not just PD
# runs. On a warning, re-port the method and refresh its baseline.
_UPSTREAM_BASELINE_VLLM = "8bef9332"
_UPSTREAM_BASELINES = {
    "NixlBaseConnectorWorker.register_kv_caches":
    "56de29ad083a31c021e725c9806b0288b4a995a8f081a0085f01df33076af0b7",
    "NixlBaseConnectorWorker.initialize_host_xfer_buffer":
    "691842f58580db960feb5115cbe844a608edbfc358b34b74df9e4e8711c65619",
}

# The upstream methods, captured before the patches at the bottom of this module.
# A re-executed module (importlib.reload) keeps its first capture, not its own patch.
_UPSTREAM_METHODS: dict[str, Callable[..., Any]] = globals().get("_UPSTREAM_METHODS") or {
    qualname: getattr(NixlBaseConnectorWorker,
                      qualname.rsplit(".", 1)[1])
    for qualname in (*_UPSTREAM_BASELINES, "NixlBaseConnectorWorker.add_remote_agent")
}
UPSTREAM_REGISTER_KV_CACHES = _UPSTREAM_METHODS["NixlBaseConnectorWorker.register_kv_caches"]
UPSTREAM_INITIALIZE_HOST_XFER_BUFFER = _UPSTREAM_METHODS["NixlBaseConnectorWorker.initialize_host_xfer_buffer"]
UPSTREAM_ADD_REMOTE_AGENT = _UPSTREAM_METHODS["NixlBaseConnectorWorker.add_remote_agent"]


def _canonical_source_digest(src: str) -> str:
    """Return a version-stable SHA-256 over the *semantic* tokens of ``src``.

    Drops comments, the leading docstring, and every layout token (newlines,
    indentation), keeping only the ordered token *strings*. This makes the
    digest insensitive to pure reformatting (black vs yapf, line wrapping) so
    only a genuine logic change in upstream trips the drift warning. Stable
    across CPython 3.10–3.12 for code without version-specific syntax.

    Args:
        src: Source text of a single function definition.

    Returns:
        Hex SHA-256 digest of the canonical token stream.
    """
    dedented = textwrap.dedent(src)
    values: list[str] = []
    depth = 0
    def_colon_seen = False
    doc_dropped = False
    for tok in tokenize.generate_tokens(io.StringIO(dedented).readline):
        tok_type, tok_str = tok.type, tok.string
        if tok_type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                        tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        if tok_type == tokenize.OP and tok_str in "([{":
            depth += 1
        elif tok_type == tokenize.OP and tok_str in ")]}":
            depth -= 1
        elif tok_type == tokenize.OP and tok_str == ":" and depth == 0 and not def_colon_seen:
            # Colon that closes the ``def ...():`` header — the body starts next.
            def_colon_seen = True
            values.append(tok_str)
            continue
        if def_colon_seen and not doc_dropped and tok_type == tokenize.STRING:
            doc_dropped = True  # Drop the function docstring.
            continue
        values.append(tok_str)
    return hashlib.sha256(" ".join(values).encode()).hexdigest()


def _warn_if_upstream_drifted() -> None:
    """Warn (never raise) for each copied upstream method that has drifted.

    Best-effort: a method whose source cannot be read or tokenized is skipped,
    so a diagnostic aid never breaks plugin registration.
    """
    for qualname, baseline in _UPSTREAM_BASELINES.items():
        try:
            live_digest = _canonical_source_digest(inspect.getsource(inspect.unwrap(_UPSTREAM_METHODS[qualname])))
        except (OSError, TypeError, tokenize.TokenError, IndentationError, RecursionError):
            continue  # Source unavailable (C/builtin) or unparseable.
        if live_digest != baseline:
            logger.warning(
                "[HPU] %s has drifted from the vllm %s baseline that vllm_gaudi's HPU NIXL override was "
                "ported from (live token digest %s != baseline %s). The override may now register stale NIXL "
                "regions. Re-port it from the current upstream method and refresh _UPSTREAM_BASELINES.", qualname,
                _UPSTREAM_BASELINE_VLLM, live_digest, baseline)


def _hpu_kv_layer_views(spec: KVCacheSpec, k: torch.Tensor, v: torch.Tensor, base: int) -> dict[str, torch.Tensor]:
    """The ``slice_for_tp_transfer`` views of a layer whose K and V are separate tensors.

    K and V are each viewed as logical ``[B, H, N, C]`` bytes on the meta device,
    with their real strides, at their byte offset from ``base``. The components are
    named ``k`` and ``v`` (``k/<sub>`` for a spec with components), as
    ``MultiComponentSpec.slice_for_tp_transfer`` names them, so TP slicing pairs K
    with K and V with V.

    Args:
        spec: The layer's KV cache spec.
        k: The layer's ``[B, N, H, C]`` K cache.
        v: The layer's ``[B, N, H, C]`` V cache.
        base: The address the offsets count from: the region base, ``min`` of both.

    Returns:
        Component name to its byte view.
    """
    views: dict[str, torch.Tensor] = {}
    for name, cache in (("k", k), ("v", v)):
        block = byte_view(cache.permute(0, 2, 1, 3))
        block = block.as_strided(block.shape, block.stride(), cache.data_ptr() - base)
        for sub, view in spec.slice_for_tp_transfer(block).items():
            views[f"{name}/{sub}".rstrip("/")] = view
    return views


def _check_kv_pair(layer_name: str, k: torch.Tensor, v: torch.Tensor, num_blocks: int) -> None:
    """Raise if K and V of a layer cannot share one region's geometry.

    Args:
        layer_name: The layer, for the error message.
        k: The layer's K cache.
        v: The layer's V cache.
        num_blocks: The blocks the region must hold.

    Raises:
        NotImplementedError: K and V differ in shape, block stride, dtype or
            device (e.g. ``head_size_v != head_size``), or their blocks overlap.
    """
    if (k.shape != v.shape or k.stride(0) != v.stride(0) or k.dtype != v.dtype or k.device != v.device):
        raise NotImplementedError(
            f"NIXL on HPU needs K and V of {layer_name!r} alike: K {tuple(k.shape)}/{tuple(k.stride())}/{k.dtype}/"
            f"{k.device}, V {tuple(v.shape)}/{tuple(v.stride())}/{v.dtype}/{v.device}.")
    span = num_blocks * k.stride(0) * k.element_size()
    if abs(k.data_ptr() - v.data_ptr()) < span:
        raise NotImplementedError(f"NIXL on HPU needs K and V of {layer_name!r} in separate memory; they overlap.")


def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
    """Allocate the CPU transfer buffers for HPU KV caches.

    Replaces ``NixlBaseConnectorWorker.initialize_host_xfer_buffer`` (vllm
    8bef9332). A K/V layer, a tuple of two ``[B, N, H, C]`` tensors, gets one
    buffer of shape ``(2, B, N, H, C)`` whose memory is ``(2, B, H, N, C)`` (HND),
    so a block's head shard is one run of bytes when the TP sizes differ. Any other
    cache (MLA) gets a buffer of its own shape.

    Args:
        kv_caches: Layer name to its device KV cache.

    Raises:
        MemoryError: The host buffers do not fit.
    """
    xfer_buffers: dict[str, torch.Tensor] = {}
    hnd_order = (0, 1, 3, 2, 4)
    try:
        for layer_name, kv_cache in kv_caches.items():
            if isinstance(kv_cache, tuple):
                k = kv_cache[0]
                shape = (2, *k.shape)
                hnd_shape = tuple(shape[i] for i in hnd_order)
                xfer_buffers[layer_name] = torch.empty(hnd_shape, dtype=k.dtype, device="cpu").permute(hnd_order)
            else:
                xfer_buffers[layer_name] = torch.empty(kv_cache.shape, dtype=kv_cache.dtype, device="cpu")
    except MemoryError as e:
        logger.error("NIXLConnectorWorker gets %s.", e)
        raise

    self.host_xfer_buffers = xfer_buffers


def _hpu_register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
    """Register HPU KV caches in NIXL.

    A port of ``NixlBaseConnectorWorker.register_kv_caches`` at vllm 8bef9332
    that ends in the upstream ``_register_with_nixl()``. HPU deviations, marked
    ``# HPU:`` below:

    - Mamba, CSA-linear, HiSparse and packed (block-outermost) layouts are
      refused: their HPU cache forms are not modelled here.
    - An MLA ``[B, N, C]`` cache is passed on as a ``[B, 1, N, C]`` view, the
      upstream contract, for registration, ``device_kv_caches`` and host buffers.
    - A K/V layer is one region at ``min`` of the K and V addresses. K and V are
      two non-contiguous views at their byte offsets (``_hpu_kv_layer_views``);
      ``block_stride`` is K's, and ``block_len`` stays the full K+V page.
    - Registration ranges are tensor ranges, not storage ranges: only
      ``torch.Tensor.data_ptr`` returns the HPU physical address.

    Args:
        kv_caches: Layer name to its HPU KV cache.

    Raises:
        NotImplementedError: The model uses a feature the HPU port refuses, or a
            layer's K and V cannot share one region.
    """
    # HPU: refuse the cache forms this port does not model.
    config = self.kv_cache_config
    refused = [
        feature for feature, used in (
            ("Mamba/SSM layers", self._has_mamba),
            ("CSA-linear caches", self._is_csa_linear),
            ("HiSparse host-resident cache groups", any(group.host_resident for group in config.transfer_groups)),
            (f"the packed KV cache layout {self.kv_cache_layout}", self._has_packed_cache),
        ) if used
    ]
    if refused:
        raise NotImplementedError(f"NIXL KV transfer on HPU does not support {', '.join(refused)}.")

    # HPU: MLA caches come as [B, N, C]; hand the connector [B, 1, N, C] views.
    kv_caches = dict(kv_caches)
    for name, cache in kv_caches.items():
        if isinstance(self._layer_specs.get(name), MLAAttentionSpec) and isinstance(cache, torch.Tensor):
            kv_caches[name] = cache.unsqueeze(1) if cache.ndim == 3 else cache

    group_by_layer = config.transfer_group_index_by_layer
    group_num_blocks = [(config.hisparse_host_num_blocks if group.host_resident else 0) or config.num_blocks
                        for group in config.transfer_groups]
    physical_blocks_per_group = [1] * len(group_num_blocks)
    for name, cache in kv_caches.items():
        group_id = group_by_layer.get(name)
        # HPU: a K/V tuple has no .ndim; K carries the block dim.
        first = cache[0] if isinstance(cache, tuple) else cache
        if group_id is not None and name in self._layer_specs and first.ndim > 1:
            physical_blocks_per_group[group_id] = max(1, first.shape[0] // group_num_blocks[group_id])
    self._physical_blocks_per_group = physical_blocks_per_group
    first_cache = next(iter(kv_caches.values()))
    self.transfer_topo = TransferTopology(
        tp_rank=self.transfer_tp_rank,
        tp_size=self.transfer_tp_size,
        block_size=self.block_size,
        engine_id=self.engine_id,
        is_mla=self.use_mla,
        total_num_kv_heads=1 if self.use_mla else self.model_config.get_total_num_kv_heads(),
        attn_backends=self.attn_backends,
        dcp_size=self.dcp_size,
        # HPU: shape of the first tensor, not of a K/V tuple.
        tensor_shape=(first_cache[0] if isinstance(first_cache, tuple) else first_cache).shape,
        is_mamba=False,
    )
    self.compat_hash = compute_nixl_compatibility_hash(
        self.vllm_config,
        self._compat_backend_name(),
        transfer_mode=self._TRANSFER_MODE,
    )

    if self.use_host_buffer:
        self.initialize_host_xfer_buffer(kv_caches=kv_caches)
        assert len(self.host_xfer_buffers) == len(kv_caches), \
            f"host_buffer: {len(self.host_xfer_buffers)}, kv_caches: {len(kv_caches)}"
        xfer_buffers = self.host_xfer_buffers
    else:
        xfer_buffers = kv_caches
        assert not self.host_xfer_buffers, \
            f"host_xfer_buffer should not be initialized when kv_buffer_device is {self.kv_buffer_device}"

    logger.info("Registering KV_Caches. use_mla: %s, kv_buffer_device: %s, use_host_buffer: %s", self.use_mla,
                self.kv_buffer_device, self.use_host_buffer)

    registration_ranges: dict[tuple[int, str], tuple[int, int, int]] = {}
    layout = KVCacheLayout[self.kv_cache_layout].layer_view_order
    region_mem_types: list[str] = []
    base_addrs: list[int] = []
    region_layers: list[list[str]] = []
    regions: list[tuple[int, int, int, int, str]] = []

    # Each layer is a region, in model-layer order so P and D regions align.
    for layer_name in sorted(xfer_buffers, key=_upstream_worker._region_sort_key):
        cache = xfer_buffers[layer_name]
        layer_spec = self._layer_specs.get(layer_name)
        if layer_spec is None:
            logger.debug(
                "Skipping layer %s as no KVCache spec is present. "
                "This is likely because the layer is sharing its KV cache", layer_name)
            continue
        group_id = group_by_layer[layer_name]
        physical_blocks = self._physical_blocks_per_group[group_id]
        block_len = layer_spec.page_size_bytes // physical_blocks
        num_blocks = group_num_blocks[group_id] * physical_blocks
        # HPU: K and V are two tensors: a tuple on device, dim 0 of the host buffer.
        is_kv = isinstance(kv_caches[layer_name], tuple)
        tensors = [cache[0], cache[1]] if is_kv else [cache]
        first = tensors[0]
        logger.debug("Registering layer %s with cache shape: %s", layer_name, first.shape)
        if first.device.type == "cpu":
            mem_type = "DRAM"
            region_device_id = 0
        else:
            mem_type = self.nixl_memory_type
            region_device_id = max(first.get_device(), 0)
            self.device_id = region_device_id
        # HPU: register tensor ranges; storage data_ptr is not the physical address.
        for tensor in tensors:
            start = tensor.data_ptr()
            registration_ranges.setdefault(
                (start, mem_type),
                (start, start + tensor.shape[0] * tensor.stride(0) * tensor.element_size(), region_device_id),
            )

        # When there's a mismatch between kbs<>bs, we rely on HMA to ensure
        # caches are either [NB, PS] or [NB*r, PS/r] where r is bs/kbs.
        if physical_blocks == 1 and first.shape[0] < num_blocks:
            raise AssertionError("KV cache tensor has too few "
                                 f"blocks; layer={layer_name}, "
                                 f"expected_num_blocks={num_blocks}, "
                                 f"cache_shape={tuple(first.shape)}, "
                                 f"cache_stride={tuple(first.stride())}, "
                                 f"layer_spec={type(layer_spec).__name__}, "
                                 f"backend={self.backend_name}, "
                                 "all_backends="
                                 f"{[backend.get_name() for backend in self.attn_backends]}, "
                                 f"kv_cache_layout={self.kv_cache_layout}")

        if first.ndim == 1:
            # Flat byte view: HMA tensors shared between layer types carry
            # no block dimension, so stride(0) is 1 byte. Blocks abut.
            block_stride = block_len
        else:
            block_stride = first.stride(0) * first.element_size()
            if self.use_host_buffer and not is_kv:
                # Host staging allocates compact blocks, dropping page
                # padding, so a block holds its stride, not the padded page.
                block_len = block_stride
        base = min(tensor.data_ptr() for tensor in tensors)
        if is_kv:
            # HPU: K and V views at their offsets from base. Never contiguous:
            # a whole-block move from base would read K blocks b and b+1, not V.
            k, v = tensors
            _check_kv_pair(layer_name, k, v, num_blocks)
            views = _hpu_kv_layer_views(layer_spec, k, v, base)
            contiguous = False
        elif first.ndim == 4 and layer_spec.has_layer_views:
            block = byte_view(first)
            # A block is one run of bytes unless its heads are apart in
            # memory (LHBNC or BHLNC with several heads): its last byte
            # is then past its `numel`-th.
            last_byte = block[0, -1, -1, -1].storage_offset()
            contiguous = last_byte + 1 == block[0].numel()
            views = layer_spec.slice_for_tp_transfer(block)
        else:
            block = self._transfer_block(layer_spec, group_id, block_len, layout)
            contiguous = True
            views = layer_spec.slice_for_tp_transfer(block)
        self._layer_views[layer_name] = (views, contiguous)
        # Layers that view the same blocks are one region.
        region = (base, block_len, block_stride, group_id, mem_type)
        if region in regions:
            region_layers[regions.index(region)].append(layer_name)
            continue
        regions.append(region)
        region_layers.append([layer_name])
        base_addrs.append(base)
        self.block_len_per_layer.append(block_len)
        self.block_stride_per_layer.append(block_stride)
        self.region_group_ids.append(group_id)
        self.region_num_blocks.append(num_blocks)
        region_mem_types.append(mem_type)

    logger.debug("Different block lengths collected: %s", set(self.block_len_per_layer))
    self.kv_caches_base_addr[self.engine_id][self.tp_rank] = base_addrs
    self.num_regions = len(base_addrs)
    self.region_mem_types = region_mem_types
    self._set_region_layers(region_layers)
    self._mixed_mem_types = len(set(region_mem_types)) > 1
    self._skip_dram_xfer = self._leaves_dram_xfer_to_host_leader()
    if self._mixed_mem_types:
        assert self.use_mla, "Mixed-device KV registration is only supported for MLA models."
    self._registration_ranges = {
        mem_type: [(start, end - start, device_id, "")
                   for (_, cache_mem_type), (start, end, device_id) in registration_ranges.items()
                   if cache_mem_type == mem_type]
        for mem_type in sorted(set(region_mem_types)) if not (mem_type == "DRAM" and self._skip_dram_xfer)
    }

    self.device_kv_caches = kv_caches
    self.dst_num_blocks[self.engine_id] = self.num_blocks

    if self._has_agent:
        self._register_with_nixl()


def _hpu_add_remote_agent(self, nixl_agent_meta, *args, **kwargs) -> str:
    """Refuse a remote rank whose layer views differ from those of its stage's first rank.

    Wraps ``NixlBaseConnectorWorker.add_remote_agent``. Upstream computes a remote
    stage's byte ranges once, from the views of the first rank added, and reuses
    them for every later rank. That holds when the views come from the layout
    alone. On the HPU device buffer the offset of V is its distance from K, two
    separate allocations, so it differs between ranks. A worker that pairs with
    several ranks of a stage (pull from a larger TP, push to a larger TP) would
    then move the wrong bytes for all but the first rank.

    Args:
        nixl_agent_meta: The remote rank's handshake metadata.
        *args: Passed on to the upstream method.
        **kwargs: Passed on to the upstream method.

    Returns:
        The remote agent name, from the upstream method.

    Raises:
        NotImplementedError: The rank's layer views differ from the first rank's.
    """
    bound = inspect.signature(UPSTREAM_ADD_REMOTE_AGENT).bind(self, nixl_agent_meta, *args, **kwargs)
    bound.apply_defaults()
    key = (nixl_agent_meta.engine_id, bound.arguments["remote_pp_rank"])
    if not hasattr(self, "_hpu_first_remote_views"):
        self._hpu_first_remote_views = {}
        self._hpu_refused_remote_engines = set()
    message = (f"Engine {key[0]} lays out its KV layers differently on its TP ranks, but the NIXL byte ranges of "
               "a stage come from its first rank. On HPU this happens when a worker pairs with several remote "
               "ranks through device memory; use kv_buffer_device=cpu or equal TP sizes.")
    # A refused handshake is retried per request: refuse before upstream loads the agent again.
    if key[0] in self._hpu_refused_remote_engines:
        raise NotImplementedError(message)
    stage = self._remote_stages.get(key[0], {}).get(key[1])
    if stage is None or not stage.byte_ranges:
        self._hpu_first_remote_views[key] = nixl_agent_meta.layer_meta_tensors
    elif nixl_agent_meta.layer_meta_tensors != self._hpu_first_remote_views.get(key):
        self._hpu_refused_remote_engines.add(key[0])
        raise NotImplementedError(message)
    return UPSTREAM_ADD_REMOTE_AGENT(self, nixl_agent_meta, *args, **kwargs)


_warn_if_upstream_drifted()

# Patch the base worker so the pull and push workers both pick up the HPU port.
NixlBaseConnectorWorker.register_kv_caches = _hpu_register_kv_caches
NixlBaseConnectorWorker.initialize_host_xfer_buffer = initialize_host_xfer_buffer
NixlBaseConnectorWorker.add_remote_agent = _hpu_add_remote_agent
