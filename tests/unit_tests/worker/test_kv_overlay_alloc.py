# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for the shared-backing overlay KV allocation (issue #1832).

vLLM core reserves ONE backing allocation that every uniform-page KV cache
group overlays: ``num_blocks`` counts shared-pool pages of ``bytes_per_block``
bytes, and a block id lives at that page whichever group owns it. The HPU
runner materializes the overlay as one K and one V backing per layer region,
with each layer's flat-slot view taken at its own kernel granularity. These
tests pin, without any HPU:

* detection: only multi-group pure-attention uniform-page configs opt in;
* shape: every layer's view matches the backend's flat-slot shape at its own
  kernel granularity (virtual block splitting included);
* aliasing: overlaying groups' views tile the same page bytes per block id --
  the invariant that makes the shared pool sound;
* isolation: layers of different regions never alias;
* pad rows: every group's trailing pad row lands in the pad page, past all
  real block pages of every overlaying group;
* budget: the whole allocation is one reservation
  (``regions * (num_blocks + 1) * page`` bytes), not one per group.
"""
import pytest

pytest.importorskip("habana_frameworks.torch")

from types import SimpleNamespace  # noqa: E402

import torch  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    FullAttentionManager, SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor,
)

from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1  # noqa: E402
from vllm_gaudi.v1.worker.hpu_model_runner import (  # noqa: E402
    HPUModelRunner, _uniform_page_attn_groups, allocate_overlay_kv_caches,
)

BF16 = torch.bfloat16
# Gemma-4-class surrogate geometry: 4:1 head dims over 4:1 token counts give
# both layer types the same 524288-byte page (128 tokens x 2 heads x 512).
SPEC_FULL = AttentionSpec(block_size=128, num_kv_heads=2, head_size=512, dtype=BF16)
SPEC_SW = AttentionSpec(block_size=512, num_kv_heads=2, head_size=128, dtype=BF16)
PAGE = 524288
NUM_BLOCKS = 64


def _hpu_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
    """The HPU backend's flat-slot shape: (slots, num_kv_heads, head_size)."""
    return (num_blocks * block_size, num_kv_heads, head_size)


def _config(num_blocks=NUM_BLOCKS, group_layers=(), page=PAGE):
    """A KVCacheConfig with one single-layer group per (manager, spec) pair.

    ``group_layers`` holds (manager_kind, layer_name, spec) tuples; the
    tensors follow the core plan for uniform-page groups: every group aliases
    byte 0, so each tensor has the full backing size and block_stride = page.
    """
    groups, tensors = [], []
    size = page * num_blocks
    for kind, name, spec in group_layers:
        if kind == "sw":
            config = SlidingWindowManager.layer_config(spec, sliding_window=512)
        else:
            config = FullAttentionManager.layer_config(spec)
        group = KVCacheGroup.from_layers({name: config})
        groups.append(group)
        tensors.append(
            KVCacheTensor(size=size, layers=group.layer_names, layer_stride=size, block_stride=page, offset=0))
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=tensors, kv_cache_groups=groups)


def _surrogate(num_blocks=NUM_BLOCKS):
    """Five 512-token sliding groups + one 128-token full-attention group."""
    return _config(num_blocks, [("sw", f"model.layers.{i}.self_attn", SPEC_SW)
                                for i in range(1, 6)] + [("full", "model.layers.0.self_attn", SPEC_FULL)])


def _allocate(config, kernels=None):
    overlay = _uniform_page_attn_groups(config)
    assert overlay is not None
    groups, page = overlay
    if kernels is None:
        kernels = {gid: 128 for gid in range(len(config.kv_cache_groups))}
    return allocate_overlay_kv_caches(config, groups, page, kernels, config.num_blocks, torch.device("cpu"),
                                      _hpu_kv_cache_shape)


def test_overlay_detected_for_uniform_page_groups():
    overlay = _uniform_page_attn_groups(_surrogate())
    assert overlay is not None
    groups, page = overlay
    assert len(groups) == 6
    assert page == PAGE


def test_overlay_rejected_for_single_group():
    config = _config(group_layers=[("full", "model.layers.0.self_attn", SPEC_FULL)])
    assert _uniform_page_attn_groups(config) is None


def test_overlay_rejected_for_mixed_pages():
    # A sliding layer whose page (131072 B) differs from the full layer's
    # (524288 B) is not a uniform-page placement; core would have rescaled it.
    small = AttentionSpec(block_size=512, num_kv_heads=2, head_size=64, dtype=BF16)
    config = _config(group_layers=[("sw", "model.layers.1.self_attn",
                                    small), ("full", "model.layers.0.self_attn", SPEC_FULL)])
    assert _uniform_page_attn_groups(config) is None


def test_overlay_rejected_for_host_resident_tensors():
    config = _surrogate()
    config.kv_cache_tensors[0].host_resident = True
    assert _uniform_page_attn_groups(config) is None


def test_views_match_backend_shapes_and_budget():
    config = _surrogate()
    kv_caches, stats = _allocate(config)
    full = kv_caches["model.layers.0.self_attn"]
    assert full[0].shape == ((NUM_BLOCKS + 1) * 128, 2, 512)
    assert full[1].shape == ((NUM_BLOCKS + 1) * 128, 2, 512)
    sw = kv_caches["model.layers.3.self_attn"]
    # Virtual block splitting: four 128-token kernel rows per 512-token block.
    assert sw[0].shape == ((4 * NUM_BLOCKS + 1) * 128, 2, 128)
    assert sw[1].shape == ((4 * NUM_BLOCKS + 1) * 128, 2, 128)
    assert full[2] is None and full[3] is None and sw[2] is None and sw[3] is None
    # One reservation for the whole placement, padded by one page per region.
    assert stats["backing_bytes"] == (NUM_BLOCKS + 1) * PAGE
    assert stats["regions"] == 1
    # The legacy per-layer allocation would need len(groups) times this.
    assert stats["backing_bytes"] * len(config.kv_cache_groups) > (NUM_BLOCKS + 1) * PAGE


def test_overlaying_groups_alias_the_same_pages():
    config = _surrogate()
    kv_caches, _ = _allocate(config)
    full = kv_caches["model.layers.0.self_attn"][0]
    sw = kv_caches["model.layers.3.self_attn"][0]
    # Sliding block 7 spans slots [7*512, 8*512); full block 7 spans
    # [7*128, 8*128). Both cover the same backing bytes (page 7).
    sw[7 * 512:8 * 512] = 1.5
    assert torch.full(((8 - 7) * 128, 2, 512), 1.5, dtype=BF16).equal(full[7 * 128:8 * 128])
    full[9 * 128:10 * 128] = -2.5
    assert torch.full(((10 - 9) * 512, 2, 128), -2.5, dtype=BF16).equal(sw[9 * 512:10 * 512])
    # ... and disjoint block ids never alias.
    assert float(sw[11 * 512:(11 + 1) * 512].abs().max()) == 0.0


def test_regions_never_alias():
    groups = []
    for kind, names in (("sw", ("sw0", "sw1")), ("full", ("full0", "full1"))):
        spec = SPEC_SW if kind == "sw" else SPEC_FULL
        if kind == "sw":
            config = {n: SlidingWindowManager.layer_config(spec, sliding_window=512) for n in names}
        else:
            config = {n: FullAttentionManager.layer_config(spec) for n in names}
        groups.append(KVCacheGroup.from_layers(config))
    size = PAGE * NUM_BLOCKS
    tensors = [
        KVCacheTensor(size=size, layers=g.layer_names, layer_stride=size, block_stride=PAGE, offset=0) for g in groups
    ]
    config = KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=tensors, kv_cache_groups=groups)
    kv_caches, stats = _allocate(config)
    assert stats["regions"] == 2
    assert stats["backing_bytes"] == 2 * (NUM_BLOCKS + 1) * PAGE
    # Region l is every tensor's layer l: the core plan places each group's
    # layer l at offset + l * layer_stride with all tensors aliasing byte 0,
    # so sw0 and full0 share region 0's backing, sw1 and full1 share region
    # 1's, and the two backings are disjoint. Write page 3 through region 0
    # and page 5 through region 1, so region 1's page-3 rows are never
    # written.
    for sw_name, full_name, page in (("sw0", "full0", 3), ("sw1", "full1", 5)):
        sw = kv_caches[sw_name][0]
        full = kv_caches[full_name][0]
        sw[page * 512:(page + 1) * 512] = 4.0
        assert torch.full((128, 2, 512), 4.0, dtype=BF16).equal(full[page * 128:(page + 1) * 128])
    # The two regions are disjoint backings: region 0's page-3 write never
    # shows up in region 1's untouched page-3 views, and each region's own
    # write reads back through both of its layer views.
    assert float(kv_caches["full1"][0][3 * 128].abs().max()) == 0.0
    assert float(kv_caches["sw1"][0][3 * 512].abs().max()) == 0.0
    assert float(kv_caches["sw1"][0][5 * 512][0].abs().max()) == 4.0
    assert float(kv_caches["full0"][0][3 * 128].abs().max()) == 4.0


def test_pad_rows_live_in_the_shared_pad_page():
    config = _surrogate()
    kv_caches, _ = _allocate(config)
    full = kv_caches["model.layers.0.self_attn"][0]
    sw = kv_caches["model.layers.3.self_attn"][0]
    # Last real page, shared by both interpretations, then the pad page.
    sw[(NUM_BLOCKS - 1) * 512:NUM_BLOCKS * 512] = 0.5
    full[NUM_BLOCKS * 128:] = 2.0
    # Full pad block 64 and sliding pad kernel row 4*64 share the pad page.
    assert torch.full((128, 2, 512), 2.0, dtype=BF16).equal(full[NUM_BLOCKS * 128:(NUM_BLOCKS + 1) * 128])
    assert torch.full((128, 2, 128), 2.0, dtype=BF16).equal(sw[4 * NUM_BLOCKS * 128:(4 * NUM_BLOCKS + 1) * 128])
    # Real data survived the pad write: the pad page is past every real
    # page, whichever group's granularity reads it.
    assert float(full[(NUM_BLOCKS - 1) * 128].flatten()[0]) == 0.5
    assert float(sw[(NUM_BLOCKS - 1) * 512].flatten()[0]) == 0.5


def test_non_dividing_kernel_block_size_is_refused():
    config = _surrogate()
    kernels = {gid: 300 for gid in range(len(config.kv_cache_groups))}
    with pytest.raises(ValueError, match="does not divide"):
        _allocate(config, kernels=kernels)


def _stub_runner(groups):
    """HPUModelRunner without __init__ (same pattern as the sliding-window
    tests): the group-id helpers read only these attributes."""
    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner._sliding_window_kv_storage = True
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
    return runner


def test_sliding_window_group_ids_multi_group():
    # Upstream's n:1 grouping splits the 5 sliding layers into 5 groups; the
    # window metadata routes each layer through its own group.
    config = _surrogate()
    runner = _stub_runner(config.kv_cache_groups)
    assert runner._get_sliding_window_group_ids() == [0, 1, 2, 3, 4]
    assert runner._get_sliding_window_group_id() == 0


def test_sliding_window_group_ids_storage_off():
    config = _surrogate()
    runner = _stub_runner(config.kv_cache_groups)
    runner._sliding_window_kv_storage = False
    assert runner._get_sliding_window_group_ids() == []
    assert runner._get_sliding_window_group_id() is None


def test_sliding_window_group_ids_single_group():
    config = _config(group_layers=[("sw", "model.layers.1.self_attn",
                                    SPEC_SW), ("full", "model.layers.0.self_attn",
                                               SPEC_FULL), ("full", "model.layers.5.self_attn", SPEC_FULL)])
    runner = _stub_runner(config.kv_cache_groups)
    assert runner._get_sliding_window_group_ids() == [0]


def test_metadata_carries_by_group_window_fields():
    by_group_slots = torch.zeros((2, 3, 4), dtype=torch.int64)
    by_group_blocks = torch.zeros((2, 12), dtype=torch.int32)
    metadata = HPUAttentionMetadataV1.make_prefill_metadata(attn_bias=None,
                                                            block_list=None,
                                                            context_lens_tensor=None,
                                                            seq_lens_tensor=None,
                                                            slot_mapping=None,
                                                            block_size=128,
                                                            window_slot_mapping_by_group=by_group_slots,
                                                            window_block_list_by_group=by_group_blocks)
    assert torch.equal(metadata.window_slot_mapping_by_group, by_group_slots)
    assert torch.equal(metadata.window_block_list_by_group, by_group_blocks)
    assert metadata.window_slot_mapping is None
    # Defaults keep the legacy single-group contract byte-identical.
    again = HPUAttentionMetadataV1.make_prefill_metadata(attn_bias=None,
                                                         block_list=None,
                                                         context_lens_tensor=None,
                                                         seq_lens_tensor=None,
                                                         slot_mapping=None,
                                                         block_size=128)
    assert again.window_slot_mapping_by_group is None
    assert again.window_block_list_by_group is None


def test_metadata_decode_carries_by_group_window_fields():
    by_group_slots = torch.zeros((2, 3, 1), dtype=torch.int32)
    by_group_blocks = torch.zeros((2, 5), dtype=torch.int32)
    metadata = HPUAttentionMetadataV1.make_decode_metadata(block_list=torch.zeros(4, dtype=torch.int32),
                                                           block_usage=torch.ones(4, dtype=torch.int32),
                                                           block_groups=torch.zeros(4, dtype=torch.int32),
                                                           input_positions=None,
                                                           slot_mapping=torch.zeros(3, dtype=torch.int32),
                                                           block_size=128,
                                                           window_block_list=torch.zeros(5, dtype=torch.int32),
                                                           window_block_usage=torch.ones(5, dtype=torch.int32),
                                                           window_block_groups=torch.zeros(5, dtype=torch.int32),
                                                           window_slot_mapping=None,
                                                           chunked_block_list=None,
                                                           chunked_block_usage=None,
                                                           chunked_block_groups=None,
                                                           window_slot_mapping_by_group=by_group_slots,
                                                           window_block_list_by_group=by_group_blocks)
    assert torch.equal(metadata.window_slot_mapping_by_group, by_group_slots)
    assert torch.equal(metadata.window_block_list_by_group, by_group_blocks)
    assert metadata.is_prompt is False
