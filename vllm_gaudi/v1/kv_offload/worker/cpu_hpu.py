# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.worker import (
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker

logger = init_logger(__name__)


@dataclass
class Transfer:
    job_id: int
    stream: torch.hpu.Stream
    start_event: torch.Event
    end_event: torch.Event
    num_bytes: int


def expand_block_ids(
    block_ids: np.ndarray,
    block_size_factor: int,
    output: np.ndarray,
    skip_count: int = 0,
):
    """
    Convert a list of block IDs to a list of matching block ids,
    assuming each block is composed of actual block_size_factor blocks.
    Outputs to output tensor.
    The first skip_count blocks will be skipped.
    Note that skip_count must be less than block_size_factor.

    For example, if block_ids = [0, 1, 3] and block_size_factor =  4,
    then it yields [0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]
    since 0 maps to [0, 1, 2, 3]
    1 maps to [4, 5, 6, 7]
    and 3 maps to [12, 13, 14, 15]
    """
    assert skip_count < block_size_factor

    first_range = np.arange(skip_count, block_size_factor)
    full_range = np.arange(0, block_size_factor)

    output_idx = 0
    for i, block_id in enumerate(block_ids):
        base_block_id = block_id * block_size_factor
        indices = first_range if i == 0 else full_range
        output_end_idx = output_idx + len(indices)
        output[output_idx:output_end_idx] = base_block_id + indices
        output_idx = output_end_idx


def SingleDirectionOffloadingHandler_init_(
    self,
    gpu_tensors: list[torch.Tensor],
    cpu_tensors: list[torch.Tensor],
    block_size_factor: int,
    kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
    gpu_to_cpu: bool,
):
    """
    Initialize a SingleDirectionOffloadingHandler.

    Args:
        gpu_tensors: list of GPU KV cache tensors.
            Each of shape (num_gpu_blocks, gpu_page_size_bytes) with dtype int8.
        cpu_tensors: list of CPU KV cache tensors.
            Each of shape (num_cpu_blocks, cpu_page_size_bytes) with dtype int8.
            Order should match gpu_tensors.
        block_size_factor: The ratio of cpu_page_size to gpu_page_size.
        kv_cache_groups_data_refs: list of CanonicalKVCacheRef per group.
        gpu_to_cpu: if True, transfer from GPU to CPU; otherwise CPU to GPU.
    """
    assert len(gpu_tensors) == len(cpu_tensors)
    assert len(gpu_tensors) > 0

    # assert a single KV group until transfer_async supports multiple groups
    assert len(kv_cache_groups_data_refs) == 1

    # assert input tensors are as expected
    for gpu_tensor, cpu_tensor in zip(gpu_tensors, cpu_tensors):
        assert gpu_tensor.dtype == torch.int8
        assert gpu_tensor.ndim == 2
        assert cpu_tensor.dtype == torch.int8
        assert cpu_tensor.ndim == 2
        assert cpu_tensor.device.type == "cpu"
        _, gpu_page_size = gpu_tensor.shape
        _, cpu_page_size = cpu_tensor.shape
        assert cpu_page_size == gpu_page_size * block_size_factor

    self.src_tensors: list[torch.Tensor] = (  # type: ignore[misc]
        gpu_tensors if gpu_to_cpu else cpu_tensors)
    self.dst_tensors: list[torch.Tensor] = (  # type: ignore[misc]
        cpu_tensors if gpu_to_cpu else gpu_tensors)
    self.gpu_to_cpu: bool = gpu_to_cpu  # type: ignore[misc]

    # GPU blocks may be smaller
    # cpu_page_size = gpu_page_size * block_size_factor.
    self.src_block_size_factor: int = 1 if self.gpu_to_cpu else block_size_factor  # type: ignore[misc]
    self.dst_block_size_factor: int = block_size_factor if self.gpu_to_cpu else 1  # type: ignore[misc]

    # per-tensor block size in bytes
    self.tensor_block_size_in_bytes = [  # type: ignore[misc]
        gpu_tensor.shape[1] for gpu_tensor in gpu_tensors
    ]

    # per-group block size in bytes
    self.group_block_size_in_bytes = []  # type: ignore[misc]
    for kv_cache_group_data_refs in kv_cache_groups_data_refs:
        group_block_size_in_bytes = 0
        for kv_cache_data_ref in kv_cache_group_data_refs:
            # TODO(orozery): use kv_cache_data_ref.page_size_bytes
            # once swap_blocks support it
            group_block_size_in_bytes += self.tensor_block_size_in_bytes[kv_cache_data_ref.tensor_idx]
        self.group_block_size_in_bytes.append(group_block_size_in_bytes)

    # job_id -> event
    self._transfer_events: dict[int, torch.Event] = {}  # type: ignore[misc]
    # queue of transfers (job_id, stream, event)
    self._transfers: deque[Transfer] = deque()  # type: ignore[misc]
    # list of HPU streams available for re-use
    self._stream_pool: list[torch.hpu.Stream] = []  # type: ignore[misc]
    # list of events available for re-use
    self._event_pool: list[torch.Event] = []  # type: ignore[misc]


def transfer_async(self, job_id: int, src_spec: LoadStoreSpec, dst_spec: LoadStoreSpec) -> bool:
    assert isinstance(src_spec, BlockIDsLoadStoreSpec)
    assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

    src_blocks = src_spec.block_ids
    dst_blocks = dst_spec.block_ids
    assert src_blocks.ndim == 1
    assert dst_blocks.ndim == 1

    src_sub_block_count = src_blocks.size * self.src_block_size_factor
    dst_sub_block_count = dst_blocks.size * self.dst_block_size_factor
    src_sub_blocks_to_skip = -dst_blocks.size % self.src_block_size_factor

    assert dst_sub_block_count == src_sub_block_count - src_sub_blocks_to_skip

    src_to_dst = np.empty((dst_sub_block_count, 2), dtype=np.int64)
    expand_block_ids(
        src_blocks,
        self.src_block_size_factor,
        src_to_dst[:, 0],
        skip_count=src_sub_blocks_to_skip,
    )
    expand_block_ids(dst_blocks, self.dst_block_size_factor, src_to_dst[:, 1])
    src_to_dst_tensor = torch.from_numpy(src_to_dst)

    stream = self._stream_pool.pop() if self._stream_pool else torch.hpu.Stream()
    start_event = self._event_pool.pop() if self._event_pool else torch.Event(enable_timing=True)
    end_event = self._event_pool.pop() if self._event_pool else torch.Event(enable_timing=True)

    if self.gpu_to_cpu:
        # wait for model computation to finish before offloading
        stream.wait_stream(torch.hpu.current_stream())
    if self._transfers:
        last_transfer: Transfer = self._transfers[-1]
        last_event = last_transfer.end_event
        # assure job will start only after the previous one completes
        stream.wait_event(last_event)

    src_indices = src_to_dst_tensor[:, 0]
    dst_indices = src_to_dst_tensor[:, 1]

    with torch.hpu.stream(stream):
        start_event.record(stream)
        for src_tensor, dst_tensor in zip(
                self.src_tensors,
                self.dst_tensors,
        ):
            src_device_indices = src_indices.to(src_tensor.device)
            dst_device_indices = dst_indices.to(dst_tensor.device)
            target_device = dst_tensor.device.type
            dst_tensor.index_put_(
                (dst_device_indices, ),
                src_tensor.index_select(0, src_device_indices).to(target_device),
            )

        torch.hpu.synchronize()
        end_event.record(stream)

    self._transfer_events[job_id] = end_event
    self._transfers.append(
        Transfer(
            job_id=job_id,
            stream=stream,
            start_event=start_event,
            end_event=end_event,
            num_bytes=dst_sub_block_count * self.group_block_size_in_bytes[0],
        ))

    # success
    return True


def get_finished(self) -> list[TransferResult]:
    results: list[TransferResult] = []
    while self._transfers and self._transfers[0].end_event.query():
        transfer: Transfer = self._transfers.popleft()
        # elapsed_time is in milliseconds
        transfer_time = transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
        result = TransferResult(
            job_id=transfer.job_id,
            success=True,
            transfer_size=transfer.num_bytes,
            transfer_time=transfer_time,
        )
        results.append(result)
        self._stream_pool.append(transfer.stream)
        self._event_pool.append(transfer.end_event)
        self._event_pool.append(transfer.start_event)
        del self._transfer_events[transfer.job_id]
    return results


def wait(self, job_ids: set[int]) -> None:
    for job_id in job_ids:
        event = self._transfer_events.get(job_id)
        if event is not None:
            event.synchronize()


def shutdown(self) -> None:
    while self._transfers:
        transfer: Transfer = self._transfers.popleft()
        transfer.end_event.synchronize()
    self._transfer_events.clear()
    self._stream_pool.clear()
    self._event_pool.clear()
    self.src_tensors.clear()
    self.dst_tensors.clear()


def CPUOffloadingWorker_init_(
    self,
    endpoint=None,
    *,
    kv_caches: CanonicalKVCaches | None = None,
    blocks_per_chunk: int = 1,
    num_cpu_chunks: int = 0,
):
    """HPU CPUOffloadingWorker initializer.

    Allocates CPU staging tensors and composes one store-direction and one
    load-direction ``SingleDirectionOffloadingHandler`` exposed through the
    explicit ``submit_store`` / ``submit_load`` API introduced upstream in
    vLLM PR #45053.

    Since vLLM PR #72818 upstream builds the worker from a ``CPUEndpoint``,
    which owns the CPU rows and copy engines but not the device KV tensors the
    HPU handlers copy by block index. ``_hpu_create_worker`` therefore passes
    ``kv_caches`` directly and no endpoint is created on HPU.

    Args:
        endpoint: must be None. Only ``TieringOffloadingSpec.create_worker``
            passes one (over a shared region its other tiers read and write,
            which these private CPU tensors would silently bypass), so it is
            refused.
        kv_caches: canonical GPU KV cache tensors to offload.
        blocks_per_chunk: ratio of CPU page size to GPU page size, passed into
            the HPU ``SingleDirectionOffloadingHandler`` as its
            ``block_size_factor`` argument.
        num_cpu_chunks: number of CPU chunks to allocate.
    """
    if endpoint is not None or kv_caches is None:
        raise NotImplementedError("HPU CPU offloading does not support a CPU endpoint "
                                  "(TieringOffloadingSpec); use CPUOffloadingSpec.")
    # Upstream resolves GPU block IDs to device pointers against the first data
    # ref of each group (vLLM PR #56076); keep its base/stride to invert that.
    ref_tensor = kv_caches.tensors[kv_caches.group_data_refs[0][0].tensor_idx].tensor
    self._ref_base_ptr = ref_tensor.data_ptr()
    self._ref_block_stride = ref_tensor.stride(0)
    pin_memory = is_pin_memory_available()
    logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))
    gpu_tensors: list[torch.Tensor] = []
    cpu_tensors: list[torch.Tensor] = []
    for kv_cache_tensor in kv_caches.tensors:
        gpu_page_size_bytes = kv_cache_tensor.page_size_bytes
        gpu_tensor = kv_cache_tensor.tensor.view(torch.int8).view((-1, gpu_page_size_bytes))
        cpu_page_size_bytes = gpu_page_size_bytes * blocks_per_chunk
        cpu_tensor = torch.zeros(
            (num_cpu_chunks, cpu_page_size_bytes),
            dtype=torch.int8,
            device="cpu",
            pin_memory=pin_memory,
        )

        gpu_tensors.append(gpu_tensor)
        cpu_tensors.append(cpu_tensor)

    self._store_handler = SingleDirectionOffloadingHandler(
        gpu_tensors=gpu_tensors,
        cpu_tensors=cpu_tensors,
        block_size_factor=blocks_per_chunk,
        kv_cache_groups_data_refs=kv_caches.group_data_refs,
        gpu_to_cpu=True,
    )

    self._load_handler = SingleDirectionOffloadingHandler(
        gpu_tensors=gpu_tensors,
        cpu_tensors=cpu_tensors,
        block_size_factor=blocks_per_chunk,
        kv_cache_groups_data_refs=kv_caches.group_data_refs,
        gpu_to_cpu=False,
    )


def _device_ptrs_to_spec(self, device_ptrs: DevicePointers) -> GPULoadStoreSpec:
    """Recover HPU block IDs from upstream pre-resolved device pointers.

    Since vLLM PR #56076 the connector passes ``DevicePointers`` instead of a
    ``GPULoadStoreSpec``. The HPU handler copies by block index, so invert
    ``resolve_device_pointers`` for the first data ref of the single group.

    Args:
        device_ptrs: pointers built by upstream ``resolve_device_pointers``.

    Returns:
        The equivalent ``GPULoadStoreSpec``.
    """
    assert len(device_ptrs.group_block_counts) == 1
    num_blocks = device_ptrs.group_block_counts[0]
    offsets = device_ptrs.ptrs[:num_blocks].astype(np.int64) - self._ref_base_ptr
    assert not np.any(offsets % self._ref_block_stride)
    block_ids = offsets // self._ref_block_stride
    return GPULoadStoreSpec(
        block_ids.tolist(),
        group_sizes=device_ptrs.group_block_counts,
        block_indices=device_ptrs.block_indices,
    )


def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec) -> bool:
    """Async GPU -> CPU transfer."""
    return self._store_handler.transfer_async(job_id, _device_ptrs_to_spec(self, device_ptrs), dst_spec)


def submit_load(self,
                job_id: int,
                src_spec: LoadStoreSpec,
                device_ptrs: DevicePointers,
                expedited: bool = False) -> bool:
    """Async CPU -> GPU transfer; HPU has no expedited queue, so ``expedited`` is ignored."""
    del expedited
    return self._load_handler.transfer_async(job_id, src_spec, _device_ptrs_to_spec(self, device_ptrs))


def worker_get_finished(self) -> list[TransferResult]:
    return self._store_handler.get_finished() + self._load_handler.get_finished()


def worker_wait(self, job_ids: set[int]) -> None:
    self._store_handler.wait(job_ids)
    self._load_handler.wait(job_ids)


def worker_shutdown(self) -> None:
    self._store_handler.shutdown()
    self._load_handler.shutdown()


SingleDirectionOffloadingHandler.__init__ = SingleDirectionOffloadingHandler_init_
SingleDirectionOffloadingHandler.transfer_async = transfer_async
SingleDirectionOffloadingHandler.get_finished = get_finished
SingleDirectionOffloadingHandler.wait = wait
SingleDirectionOffloadingHandler.shutdown = shutdown

CPUOffloadingWorker.__init__ = CPUOffloadingWorker_init_
# The HPU worker is ready once constructed: use the base no-ops instead of
# upstream's background setup (vLLM PR #66583), which reads state set only by
# the upstream initializer.
CPUOffloadingWorker.start_deferred_setup = OffloadingWorker.start_deferred_setup
CPUOffloadingWorker.is_ready = OffloadingWorker.is_ready
CPUOffloadingWorker.submit_store = submit_store
CPUOffloadingWorker.submit_load = submit_load
CPUOffloadingWorker.get_finished = worker_get_finished
CPUOffloadingWorker.wait = worker_wait
# Upstream orders the next forward after flushed stores on the device (vLLM PR
# #71301) through handlers the HPU initializer does not create; wait on the host.
CPUOffloadingWorker.make_compute_wait = worker_wait
CPUOffloadingWorker.shutdown = worker_shutdown


def register_kv_caches(
    self,
    kv_caches: dict[str, torch.Tensor],
):
    """HPU-specific register_kv_caches.

    On HPU, get_kv_caches_4D() may return a TensorTuple (K, V pair)
    instead of a single torch.Tensor for attention layers. This override
    handles that by treating each element of the tuple as a separate
    canonical tensor (similar to the FlashAttention unbind case).

    The KV cache config is read from the connector worker instance
    (``self.kv_cache_config``) to match upstream ``OffloadingConnectorWorker``
    after vLLM PR #48150, which moved ``kv_cache_config`` off the offloading
    spec and onto the worker.
    """
    tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
    page_size_bytes: dict[str, int] = {}

    for kv_cache_group in self.kv_cache_config.kv_cache_groups:
        for layer_name, layer_kv_cache_spec in kv_cache_group.kv_cache_specs.items():
            if not isinstance(layer_kv_cache_spec, AttentionSpec):
                raise NotImplementedError(f"HPU offloading does not support {type(layer_kv_cache_spec)}")

            layer_kv_cache = kv_caches[layer_name]

            # HPU may return a TensorTuple (K, V) or a single Tensor
            cache_tensors = list(layer_kv_cache) if isinstance(layer_kv_cache, tuple) else [layer_kv_cache]

            block_tensors_for_layer = []
            for t in cache_tensors:
                assert isinstance(t, torch.Tensor)
                num_blocks = t.shape[0]
                # Compute page size from tensor shape, not storage size,
                # because HPU may have extra padding blocks in storage.
                per_tensor_page_size = t[0].numel() * t.element_size()
                # Reshape to (num_blocks, page_size_bytes) as int8
                canonical = t.contiguous().view(torch.int8).reshape(num_blocks, per_tensor_page_size)
                block_tensors_for_layer.append(canonical)

            tensors_per_block[layer_name] = tuple(block_tensors_for_layer)
            # per-tensor page size (all tensors in a TensorTuple have equal size)
            page_size_bytes[layer_name] = block_tensors_for_layer[0].shape[1]

    # Build CanonicalKVCaches.
    # After vLLM PR #51718, KVCacheTensor.layers are COALESCED into one backing
    # allocation at distinct strided offsets — they do NOT share KV data, so
    # aliasing every layer's refs to the first would offload/restore wrong data.
    # Canonicalize each layer independently and group only layers that genuinely
    # alias the same buffer (cross-layer KV sharing) by identical view identity,
    # mirroring upstream OffloadingConnectorWorker.register_kv_caches.
    block_tensors: list[CanonicalKVCacheTensor] = []
    block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)

    aliased_layers: dict[tuple[tuple[int, tuple[int, ...]], ...], list[str]] = defaultdict(list)
    for layer_name, layer_tensors in tensors_per_block.items():
        alias_key = tuple((t.data_ptr(), tuple(t.stride())) for t in layer_tensors)
        aliased_layers[alias_key].append(layer_name)

    for tensor_layer_names in aliased_layers.values():
        first_layer_name = tensor_layer_names[0]
        for tensor in tensors_per_block[first_layer_name]:
            block_tensors.append(
                CanonicalKVCacheTensor(
                    tensor=tensor,
                    page_size_bytes=page_size_bytes[first_layer_name],
                ))

            curr_tensor_idx = len(block_tensors) - 1
            for layer_name in tensor_layer_names:
                block_data_refs[layer_name].append(
                    CanonicalKVCacheRef(
                        tensor_idx=curr_tensor_idx,
                        page_size_bytes=page_size_bytes[layer_name],
                    ))

    group_data_refs: list[list[CanonicalKVCacheRef]] = []
    for kv_cache_group in self.kv_cache_config.kv_cache_groups:
        group_refs: list[CanonicalKVCacheRef] = []
        for layer_name in kv_cache_group.layer_names:
            group_refs += block_data_refs[layer_name]
        group_data_refs.append(group_refs)

    canonical_kv_caches = CanonicalKVCaches(
        tensors=block_tensors,
        group_data_refs=group_data_refs,
    )

    self._init_worker(canonical_kv_caches)


OffloadingConnectorWorker.register_kv_caches = register_kv_caches


def _hpu_get_worker(self, kv_caches: CanonicalKVCaches):
    """HPU ``CPUOffloadingSpec.get_worker`` without the CUDA/XPU platform guard.

    Upstream ``get_worker`` gates the CPU KV-offload entry point on
    ``current_platform.is_cuda_alike() or is_xpu()``, which raises on HPU. The
    HPU offloading path is implemented and validated via the
    ``CPUOffloadingWorker`` overrides in this module, so this mirrors upstream
    minus that guard, staying a thin wrapper over ``create_worker``.

    Args:
        kv_caches: canonicalized GPU KV caches to offload.

    Returns:
        The cached ``OffloadingWorker`` for this spec.
    """
    if not self._worker:
        self._worker = self.create_worker(kv_caches)

    assert self._worker is not None
    return self._worker


def _hpu_create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
    """HPU ``CPUOffloadingSpec.create_worker``: the HPU worker over private CPU tensors.

    Upstream builds a ``LocalCPUEndpoint`` (vLLM PR #72818), which would
    allocate a second set of CPU tensors that the HPU handlers never use. HPU
    has no registered device runtime, so upstream never maps a shared region
    here either.

    Args:
        kv_caches: canonicalized GPU KV caches to offload.

    Returns:
        The HPU ``CPUOffloadingWorker``.
    """
    return CPUOffloadingWorker(kv_caches=kv_caches,
                               blocks_per_chunk=self.blocks_per_chunk,
                               num_cpu_chunks=self.num_chunks)


CPUOffloadingSpec.get_worker = _hpu_get_worker
CPUOffloadingSpec.create_worker = _hpu_create_worker
