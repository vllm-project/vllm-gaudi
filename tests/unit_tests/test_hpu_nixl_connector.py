# SPDX-License-Identifier: Apache-2.0
"""HPU NIXL KV registration (hpu_nixl_connector) on vLLM's spec-driven TP slicing.

Real NIXL workers register HPU-shaped caches held in CPU memory; only NIXL, the
TP group, the attention backend and the platform are fake. A pull applies the
recorded READ descriptors with memmove, so the tests check the bytes that move.
"""
import ctypes
import dataclasses
import sys
import types
import zlib
from unittest.mock import MagicMock

import msgspec
import pytest
import torch

_HABANA_STUBS: list[str] = []
try:
    import habana_frameworks.torch.utils.experimental  # noqa: F401
except ImportError:  # CPU-only run: the connector module only needs the name, until the imports below are done.
    for _name in ("habana_frameworks", "habana_frameworks.torch", "habana_frameworks.torch.utils",
                  "habana_frameworks.torch.utils.experimental"):
        if _name not in sys.modules:
            sys.modules[_name] = types.ModuleType(_name)
            _HABANA_STUBS.append(_name)

from vllm.config import set_current_vllm_config  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import NixlAgentMetadata  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import NixlPullConnectorWorker  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import NixlPushConnectorWorker  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec, KVCacheBlockSpan, KVCacheConfig, KVCacheGroup, KVCacheMemory, KVCacheViews, MambaSpec,
    MLAAttentionSpec)

from tests.unit_tests.kv_offload.utils import create_vllm_config  # noqa: E402
from vllm_gaudi.distributed.kv_transfer.kv_connector.v1 import hpu_nixl_connector as hpu  # noqa: E402

try:
    from vllm_gaudi.v1.worker.hpu_model_runner import TensorTuple
except ImportError:  # CPU-only run without the HPU runtime: the interface of the real class.

    class TensorTuple(tuple):  # type: ignore[no-redef]

        @property
        def shape(self):
            return (len(self), *self[0].shape)

        @property
        def device(self):
            return self[0].device

        @property
        def dtype(self):
            return self[0].dtype

        def untyped_storage(self):
            return self[0].untyped_storage()

        def data_ptr(self):
            return self[0].data_ptr()


# Other test modules probe for the real habana package.
for _name in _HABANA_STUBS:
    del sys.modules[_name]

NUM_BLOCKS = 6
BLOCK_SIZE = 16
TOTAL_KV_HEADS = 12  # facebook/opt-125m
HEAD_SIZE = 4
DTYPE = torch.float16
LAYERS = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
# D's blocks and the P blocks they pull, in different orders.
LOCAL_BLOCKS = [4, 1]
REMOTE_BLOCKS = [2, 5]


class _RecordingNixl:
    """NIXL wrapper stand-in that records desc lists so desc ids resolve to bytes."""

    def __init__(self, *args, **kwargs):
        self.dlists: dict[int, list[tuple[int, int, int]]] = {}
        self.registered: list = []
        self._next_handle = 1

    def get_reg_descs(self, caches_data, mem_type):
        return caches_data

    def register_memory(self, descs, backends=None):
        self.registered.append(descs)

    def deregister_memory(self, descs):
        pass

    def get_agent_metadata(self):
        return b"agent-meta"

    def get_xfer_descs(self, blocks_data, mem_type):
        return blocks_data

    def prep_xfer_dlist(self, agent, descs, mem_type=None):
        handle = self._next_handle
        self._next_handle += 1
        self.dlists[handle] = _expand_strided_descs(descs)
        return handle

    def add_remote_agent(self, metadata):
        return "remote-agent"

    def release_dlist_handle(self, handle):
        pass

    def remove_remote_agent(self, agent):
        pass


def _expand_strided_descs(descs) -> list[tuple[int, int, int]]:
    """One (addr, len, dev) row per block of each (addr, len, dev, stride, count) row."""
    return [(int(addr) + i * int(stride), int(length), int(dev)) for addr, length, dev, stride, count in descs
            for i in range(int(count))]


@pytest.fixture
def make_worker(monkeypatch):
    """Build real NIXL workers on an HPU-like platform with a recording NIXL."""
    platform = MagicMock()
    platform.device_type = "hpu"
    platform.get_nixl_memory_type.return_value = "DRAM"
    backend = MagicMock()
    backend.get_name.return_value = "HPU_ATTN"
    backend.full_cls_name.return_value = "fake.HPU_ATTN"
    monkeypatch.setattr(base_worker, "NixlWrapper", _RecordingNixl)
    monkeypatch.setattr(base_worker, "get_current_attn_backends", lambda *args, **kwargs: [backend])
    monkeypatch.setattr(base_worker, "select_common_block_size", lambda size, *args: size)
    monkeypatch.setattr(base_worker, "current_platform", platform)
    monkeypatch.setitem(base_worker._NIXL_SUPPORTED_DEVICE, "hpu", ("cpu", "hpu"))

    def make(engine_id,
             groups,
             *,
             tp_rank=0,
             tp_size=1,
             buffer_device="hpu",
             use_mla=False,
             hybrid=False,
             worker_cls=NixlPullConnectorWorker):
        monkeypatch.setattr(base_worker, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(base_worker, "get_tensor_model_parallel_world_size", lambda: tp_size)
        config = create_vllm_config(block_size=BLOCK_SIZE)
        config.cache_config.kv_cache_layout = "LBHNC"
        config.kv_transfer_config.kv_buffer_device = buffer_device
        config.scheduler_config.disable_hybrid_kv_cache_manager = not hybrid
        # One pipeline stage: the whole model's groups are this worker's, as planning sets them.
        kv_cache_config = KVCacheConfig(num_blocks=NUM_BLOCKS,
                                        kv_cache_tensors=[],
                                        kv_cache_groups=groups,
                                        global_kv_cache_groups=tuple(groups))
        with set_current_vllm_config(config):
            worker = worker_cls(config, engine_id, kv_cache_config)
        worker.use_mla = use_mla
        return worker

    return make


def _attn_spec(tp_size: int) -> AttentionSpec:
    return AttentionSpec(block_size=BLOCK_SIZE,
                         num_kv_heads=TOTAL_KV_HEADS // tp_size,
                         head_size=HEAD_SIZE,
                         dtype=DTYPE)


def _mla_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_SIZE * 8, dtype=DTYPE)


def _groups(spec) -> list[KVCacheGroup]:
    return [KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in LAYERS})]


def _hpu_cache(*shape: int) -> torch.Tensor:
    """An HPU-style cache: flat slots plus a pad block, viewed as real blocks."""
    flat = torch.zeros(((NUM_BLOCKS + 1) * BLOCK_SIZE, *shape), dtype=DTYPE)
    return flat.view(-1, BLOCK_SIZE, *shape)[:NUM_BLOCKS]


def _hpu_kv_caches(spec: AttentionSpec, v_gap: int | None = None) -> dict:
    """Separate K and V `[B, N, H, C]` tensors per layer, as get_kv_caches_4D hands them over.

    With `v_gap`, each layer's V starts `v_gap` elements after its K ends, in one
    allocation, so V's offset from K is the same on every rank built alike.
    """
    shape = (spec.num_kv_heads, spec.head_size)
    if v_gap is None:
        return {name: TensorTuple((_hpu_cache(*shape), _hpu_cache(*shape))) for name in LAYERS}
    size = (NUM_BLOCKS + 1) * BLOCK_SIZE * spec.num_kv_heads * spec.head_size
    caches = {}
    for name in LAYERS:
        flat = torch.zeros(2 * size + v_gap, dtype=DTYPE)
        k, v = (flat[start:start + size].view(-1, BLOCK_SIZE, *shape)[:NUM_BLOCKS] for start in (0, size + v_gap))
        caches[name] = TensorTuple((k, v))
    return caches


def _hpu_mla_caches(spec: MLAAttentionSpec) -> dict:
    return {name: _hpu_cache(spec.head_size) for name in LAYERS}


def _meta(worker) -> NixlAgentMetadata:
    return msgspec.msgpack.decode(worker.xfer_handshake_metadata.agent_metadata_bytes, type=NixlAgentMetadata)


def _transfer_tensors(worker, name: str) -> list[torch.Tensor]:
    """The tensors NIXL moves for a layer: K and V, or the MLA cache."""
    cache = worker.host_xfer_buffers[name] if worker.use_host_buffer else worker.device_kv_caches[name]
    return [cache[0], cache[1]] if not worker.use_mla else [cache]


def _tag_all(workers) -> None:
    for rank, worker in enumerate(workers):
        for name in LAYERS:
            for part, tensor in enumerate(_transfer_tensors(worker, name)):
                gen = torch.Generator().manual_seed(zlib.crc32(f"{rank}/{name}/{part}".encode()))
                tensor.view(torch.int16).copy_(torch.randint(1, 30000, tensor.shape, generator=gen, dtype=torch.int16))


def _zero_all(workers) -> None:
    for worker in workers:
        for name in LAYERS:
            for tensor in _transfer_tensors(worker, name):
                raw = torch.empty(0, dtype=torch.uint8).set_(tensor.untyped_storage())
                raw.zero_()


def _pull(d, p_workers) -> None:
    """D pulls LOCAL_BLOCKS from P's REMOTE_BLOCKS, applying every READ desc pair."""
    p_tp = len(p_workers)
    for rank, p in enumerate(p_workers):
        meta = _meta(p)
        meta.engine_id = "P"
        d.add_remote_agent(meta, remote_tp_rank=rank, remote_tp_size=p_tp)
    stage = d._remote_stages["P"][0]
    assert stage.local_descs is not None and stage.xfer_side_handles
    local = d.nixl_wrapper.dlists[stage.local_descs.handle]
    for rank, handle in stage.xfer_side_handles.items():
        remote = d.nixl_wrapper.dlists[handle]
        local_ids, remote_ids = d._compute_desc_ids(stage, rank, [LOCAL_BLOCKS], [REMOTE_BLOCKS])
        assert len(local_ids) == len(remote_ids) > 0
        for i, j in zip(local_ids.tolist(), remote_ids.tolist()):
            dst, dst_len, _ = local[i]
            src, src_len, _ = remote[j]
            assert dst_len == src_len
            ctypes.memmove(dst, src, dst_len)


def _assert_pulled(d_workers, p_workers) -> None:
    """Each D rank holds its head shard of P's pulled blocks, and nothing else changed."""
    mla = d_workers[0].use_mla
    # K/V tensors are [B, N, H, C]; an MLA cache is [B, 1, N, C].
    head_dim = 1 if mla else 2
    for name in LAYERS:
        for part in range(1 if mla else 2):
            # P's full layer, heads of all P ranks side by side.
            p_full = torch.cat([_transfer_tensors(p, name)[part] for p in p_workers], dim=head_dim)
            for rank, d in enumerate(d_workers):
                tensor = _transfer_tensors(d, name)[part]
                heads = tensor.shape[head_dim]
                expected = p_full[REMOTE_BLOCKS].narrow(head_dim, rank * heads, heads)
                got = tensor[LOCAL_BLOCKS]
                assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), \
                    f"D rank {rank} {name} part {part} holds the wrong bytes"
                tensor[LOCAL_BLOCKS] = 0
    for rank, d in enumerate(d_workers):
        for name in LAYERS:
            for tensor in _transfer_tensors(d, name):
                raw = torch.empty(0, dtype=torch.uint8).set_(tensor.untyped_storage())
                assert not raw.any(), f"D rank {rank} {name}: bytes outside the pulled blocks changed"


def test_hpu_registration_matches_upstream_shape(make_worker):
    """The HPU handshake matches upstream's for the same geometry, K/V split aside."""
    spec = _attn_spec(1)
    hpu_worker = make_worker("H", _groups(spec))
    hpu_worker.register_kv_caches(_hpu_kv_caches(spec))

    # Upstream's form: one [B, H, N, 2C] tensor per layer, views of one int8 buffer.
    page = spec.page_size_bytes
    raw = torch.zeros(len(LAYERS) * NUM_BLOCKS * page, dtype=torch.int8)
    views = {
        name:
        raw[i * NUM_BLOCKS * page:(i + 1) * NUM_BLOCKS * page].view(DTYPE).view(NUM_BLOCKS, spec.num_kv_heads,
                                                                                BLOCK_SIZE, 2 * HEAD_SIZE)
        for i, name in enumerate(LAYERS)
    }
    # Upstream reads page placement from KVCacheViews.memory: LBHNC is one span per layer in pool 0.
    spans = tuple(
        KVCacheBlockSpan(pool=0, offset=i * NUM_BLOCKS * page, block_stride=page, length=page)
        for i in range(len(LAYERS)))
    memory = KVCacheMemory(base_tensors=(raw, ),
                           registration_tensors=((raw, ), ),
                           segments=spans,
                           layer_spans={
                               name: (span, )
                               for name, span in zip(LAYERS, spans)
                           })
    upstream_caches = KVCacheViews(views, memory, (BLOCK_SIZE, ))
    upstream_worker = make_worker("U", _groups(spec))
    hpu.UPSTREAM_REGISTER_KV_CACHES(upstream_worker, upstream_caches)

    h, u = _meta(hpu_worker), _meta(upstream_worker)
    assert len(h.kv_caches_base_addr) == len(u.kv_caches_base_addr) == len(LAYERS)
    for field in ("region_members", "region_group_ids", "region_num_blocks", "region_mem_types",
                  "physical_blocks_per_group", "layer_group_ids", "block_lens", "kv_cache_layout", "dcp_size",
                  "pcp_size"):
        assert getattr(h, field) == getattr(u, field), field
    assert h.layer_meta_tensors.keys() == u.layer_meta_tensors.keys()
    # K and V are separate tensors: a block of each is half the packed page.
    assert h.block_strides == [stride // 2 for stride in u.block_strides]
    for info in dataclasses.fields(NixlAgentMetadata):
        if info.default is not dataclasses.MISSING:
            default = info.default
        elif info.default_factory is not dataclasses.MISSING:
            default = info.default_factory()
        else:
            continue
        assert (getattr(h, info.name) == default) == (getattr(u, info.name) == default), info.name


def _pd_workers(make_worker, p_tp, d_tp, buffer_device, v_gap=None, p_v_gaps=None):
    """Registered P and D workers of each TP rank, V placed by `v_gap` or, on P, `p_v_gaps`."""
    p_workers: list[NixlPullConnectorWorker] = []
    d_workers: list[NixlPullConnectorWorker] = []
    for side, tp, workers in (("P", p_tp, p_workers), ("D", d_tp, d_workers)):
        spec = _attn_spec(tp)
        for rank in range(tp):
            worker = make_worker(side, _groups(spec), tp_rank=rank, tp_size=tp, buffer_device=buffer_device)
            gap = p_v_gaps[rank] if side == "P" and p_v_gaps else v_gap
            worker.register_kv_caches(_hpu_kv_caches(spec, gap))
            workers.append(worker)
    return p_workers, d_workers


# v_gap None: K and V in separate allocations. 0: V right after K, so P and D views are equal.
@pytest.mark.parametrize("p_tp,d_tp,buffer_device,v_gap", [(1, 1, "hpu", None), (1, 1, "hpu", 0), (1, 1, "cpu", None),
                                                           (1, 2, "hpu", None), (1, 2, "hpu", 0), (1, 2, "cpu", None),
                                                           (2, 1, "cpu", None)])
def test_pull_moves_k_to_k_and_v_to_v(make_worker, p_tp, d_tp, buffer_device, v_gap):
    """D pulls P's K into its K and P's V into its V, for its head shard."""
    p_workers, d_workers = _pd_workers(make_worker, p_tp, d_tp, buffer_device, v_gap=v_gap)
    _tag_all(p_workers)
    _zero_all(d_workers)
    for d in d_workers:
        _pull(d, p_workers)
    _assert_pulled(d_workers, p_workers)


@pytest.mark.parametrize("same_offsets", [True, False])
def test_pull_from_several_device_ranks_needs_equal_kv_offsets(make_worker, same_offsets):
    """A stage's byte ranges come from its first rank: a rank whose V lies elsewhere is refused."""
    p_workers, d_workers = _pd_workers(make_worker, 2, 1, "hpu", p_v_gaps=[0, 0] if same_offsets else [0, 64])
    (d, ) = d_workers
    if not same_offsets:
        with pytest.raises(NotImplementedError, match="differently on its TP ranks"):
            _pull(d, p_workers)
        # A retried handshake is refused before upstream loads the remote agent again.
        num_dlists = len(d.nixl_wrapper.dlists)
        with pytest.raises(NotImplementedError, match="differently on its TP ranks"):
            _pull(d, p_workers)
        assert len(d.nixl_wrapper.dlists) == num_dlists
        return
    _tag_all(p_workers)
    _zero_all(d_workers)
    _pull(d, p_workers)
    _assert_pulled(d_workers, p_workers)


@pytest.mark.parametrize("buffer_device", ["hpu", "cpu"])
def test_mla_layer_is_one_contiguous_region(make_worker, buffer_device):
    """A [B, N, C] MLA cache is one contiguous region and moves its bytes."""
    spec = _mla_spec()
    workers = []
    for side in ("P", "D"):
        worker = make_worker(side, _groups(spec), buffer_device=buffer_device, use_mla=True)
        caches = _hpu_mla_caches(spec)
        worker.register_kv_caches(caches)
        assert worker.num_regions == len(LAYERS)
        assert worker.block_stride_per_layer == worker.block_len_per_layer
        for name in LAYERS:
            assert worker._layer_views[name][1] is True
            cache = worker.device_kv_caches[name]
            assert cache.shape == (NUM_BLOCKS, 1, BLOCK_SIZE, spec.head_size)
            assert cache.data_ptr() == caches[name].data_ptr()
        workers.append(worker)
    p, d = workers
    _tag_all([p])
    _zero_all([d])
    _pull(d, [p])
    _assert_pulled([d], [p])


def test_unsupported_features_raise(make_worker):
    """Mamba layers and K/V pairs of different geometry are refused."""
    spec = _attn_spec(1)
    mamba = MambaSpec(block_size=BLOCK_SIZE, shapes=((2, 4), (3, 4)), dtypes=(DTYPE, DTYPE))
    groups = _groups(spec) + [KVCacheGroup.from_layers({"model.layers.2.mixer": MambaManager.layer_config(mamba)})]
    worker = make_worker("H", groups, hybrid=True)
    with pytest.raises(NotImplementedError, match="Mamba"):
        worker.register_kv_caches(_hpu_kv_caches(spec))

    caches = _hpu_kv_caches(spec)
    k, _ = caches[LAYERS[0]]
    padded_v = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, spec.num_kv_heads, HEAD_SIZE + 2, dtype=DTYPE)[..., :HEAD_SIZE]
    caches[LAYERS[0]] = TensorTuple((k, padded_v))
    worker = make_worker("H", _groups(spec))
    with pytest.raises(NotImplementedError, match="K and V"):
        worker.register_kv_caches(caches)


def test_host_buffer_is_hnd_and_installed_on_base(make_worker):
    """Host buffers keep the (2, B, N, H, C) shape over HND memory, for pull and push."""
    spec = _attn_spec(1)
    worker = make_worker("H", _groups(spec), buffer_device="cpu")
    worker.register_kv_caches(_hpu_kv_caches(spec))
    for name in LAYERS:
        buffer = worker.host_xfer_buffers[name]
        assert buffer.shape == (2, NUM_BLOCKS, BLOCK_SIZE, spec.num_kv_heads, HEAD_SIZE)
        assert buffer.permute(0, 1, 3, 2, 4).is_contiguous()
    for worker_cls in (NixlPullConnectorWorker, NixlPushConnectorWorker):
        assert worker_cls.initialize_host_xfer_buffer is hpu.initialize_host_xfer_buffer
        assert worker_cls.add_remote_agent is hpu._hpu_add_remote_agent
