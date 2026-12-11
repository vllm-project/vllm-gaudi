# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for interleaved sliding-window KV storage (issue #1832).

Window-sized storage gives the sliding layers of interleaved models (e.g.
Gemma 4: 50 sliding + 10 global layers) their own KV cache group whose blocks
the scheduler frees once they leave the window, instead of keeping
full-length KV for every layer. Covered here without any HPU:

* the worker's KV-cache layer configs: sliding decoder layers of an
  interleaved model get a ``SlidingWindowManager`` layer config (the window
  rides in the manager params, upstream semantics), full-attention layers
  and uniform sliding-window models keep ``FullAttentionManager``
  (full-length storage, the previous behavior);
* unknown managers stay refused;
* group classification (``_is_sliding_attn_group``) and the group-id picks
  (base tables follow the full-attention group; the sliding group is
  exposed for window reads/writes);
* the tail-aligned slot math over the sliding group's window-sized block
  table rows (``sliding_window_slot_ids`` / ``_trim_trailing_null_blocks``).
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("habana_frameworks.torch")

import torch  # noqa: E402
from vllm.v1.attention.backend import AttentionType  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    FullAttentionManager, MambaManager, SingleTypeKVCacheManager, SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec  # noqa: E402

import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner  # noqa: E402
from vllm_gaudi.v1.worker.hpu_model_runner import (  # noqa: E402
    HPUModelRunner, HPUEncoderOnlyAttentionSpec, _is_full_attn_group, _is_sliding_attn_group,
    _trim_trailing_null_blocks, sliding_window_slot_ids,
)

WINDOW = 1024
BLOCK_SIZE = 128
SW_FRAME = WINDOW // BLOCK_SIZE + 1  # window blocks + straddle block
SPEC_SLIDING = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=8, head_size=256, dtype=torch.bfloat16)
SPEC_GLOBAL = AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=2, head_size=512, dtype=torch.bfloat16)


class _FakeAttention:
    """Stands in for vllm Attention in the runner's isinstance dispatch."""

    def __init__(self, num_kv_heads, head_size, sliding_window=None, attn_type=AttentionType.DECODER):
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.sliding_window = sliding_window
        self.attn_type = attn_type
        self.kv_sharing_target_layer_name = None


class _ForeignManager(SingleTypeKVCacheManager):
    """A manager the HPU runner does not allocate for."""


def _runner(storage_enabled, groups=None):
    """Bypass HPUModelRunner.__init__ (needs a model and a device): the
    methods under test read only these attributes."""
    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}),
                                         cache_config=SimpleNamespace(block_size=BLOCK_SIZE, cache_dtype="auto"))
    runner.kv_cache_dtype = torch.bfloat16
    runner.shared_kv_cache_layers = {}
    runner._sliding_window_kv_storage = storage_enabled
    if groups is not None:
        runner.kv_cache_config = SimpleNamespace(kv_cache_groups=groups)
        runner.num_mamba_like_layers = 0
    return runner


def _forward_ctx(**layers):
    return layers


# --- get_kv_cache_layer_configs -------------------------------------------------


def test_sliding_layer_gets_sliding_manager(monkeypatch):
    monkeypatch.setattr(hpu_model_runner, "Attention", _FakeAttention)
    runner = _runner(storage_enabled=True)
    runner.vllm_config.compilation_config.static_forward_context = _forward_ctx(
        sliding_layer=_FakeAttention(8, 256, sliding_window=WINDOW),
        global_layer=_FakeAttention(2, 512),
    )

    layer_configs = runner.get_kv_cache_layer_configs()

    assert set(layer_configs) == {"sliding_layer", "global_layer"}
    assert layer_configs["sliding_layer"] == SlidingWindowManager.layer_config(SPEC_SLIDING, sliding_window=WINDOW)
    assert layer_configs["global_layer"] == FullAttentionManager.layer_config(SPEC_GLOBAL)


def test_storage_off_keeps_full_attention_for_sliding_layers(monkeypatch):
    """Uniform sliding-window models (and any interleaved model until the
    storage flag is on) keep the legacy full-length KV storage."""
    monkeypatch.setattr(hpu_model_runner, "Attention", _FakeAttention)
    runner = _runner(storage_enabled=False)
    runner.vllm_config.compilation_config.static_forward_context = _forward_ctx(sliding_layer=_FakeAttention(
        8, 256, sliding_window=WINDOW), )

    layer_configs = runner.get_kv_cache_layer_configs()

    assert layer_configs["sliding_layer"] == FullAttentionManager.layer_config(SPEC_SLIDING)


def test_encoder_only_layers_are_not_in_the_layer_configs(monkeypatch):
    monkeypatch.setattr(hpu_model_runner, "Attention", _FakeAttention)
    runner = _runner(storage_enabled=True)
    runner.vllm_config.compilation_config.static_forward_context = _forward_ctx(encoder_layer=_FakeAttention(
        8, 256, attn_type=AttentionType.ENCODER_ONLY), )

    assert runner.get_kv_cache_layer_configs() == {}


def test_unknown_manager_is_refused(monkeypatch):

    class _FakeAttentionLayerBase:

        def __init__(self, layer_config):
            self._layer_config = layer_config

        def get_kv_cache_config(self, vllm_config):
            return self._layer_config

    foreign = _ForeignManager.layer_config(SPEC_SLIDING)
    monkeypatch.setattr(hpu_model_runner, "Attention", _FakeAttention)
    monkeypatch.setattr(hpu_model_runner, "AttentionLayerBase", _FakeAttentionLayerBase)
    runner = _runner(storage_enabled=True)
    runner.vllm_config.compilation_config.static_forward_context = _forward_ctx(
        foreign_layer=_FakeAttentionLayerBase(foreign), )

    with pytest.raises(NotImplementedError, match="ForeignManager"):
        runner.get_kv_cache_layer_configs()


def test_mamba_manager_stays_supported(monkeypatch):

    class _FakeMambaBase:

        def __init__(self, layer_config):
            self._layer_config = layer_config

        def get_kv_cache_config(self, vllm_config):
            return self._layer_config

    mamba_cfg = MambaManager.layer_config(SPEC_SLIDING)
    monkeypatch.setattr(hpu_model_runner, "MambaBase", _FakeMambaBase)
    runner = _runner(storage_enabled=True)
    runner.vllm_config.compilation_config.static_forward_context = _forward_ctx(mamba_layer=_FakeMambaBase(mamba_cfg), )

    assert runner.get_kv_cache_layer_configs() == {"mamba_layer": mamba_cfg}


# --- group classification and pickers -------------------------------------------


def _group(manager_cls, spec=SPEC_SLIDING, layer_name="x"):
    return SimpleNamespace(
        manager_cls=manager_cls,
        distinct_specs=[spec],
        kv_cache_specs={layer_name: spec},
        layer_names=[layer_name],
    )


def test_is_sliding_attn_group():
    assert _is_sliding_attn_group(_group(SlidingWindowManager))
    assert not _is_sliding_attn_group(_group(FullAttentionManager))
    assert not _is_sliding_attn_group(_group(MambaManager))


def test_is_full_attn_group_ignores_encoder_only_and_sliding():
    assert _is_full_attn_group(_group(FullAttentionManager))
    assert not _is_full_attn_group(_group(SlidingWindowManager))
    encoder_only = _group(FullAttentionManager,
                          spec=HPUEncoderOnlyAttentionSpec(block_size=BLOCK_SIZE,
                                                           num_kv_heads=8,
                                                           head_size=256,
                                                           dtype=torch.bfloat16))
    assert not _is_full_attn_group(encoder_only)


def test_base_tables_follow_the_full_attention_group():
    sliding, full = _group(SlidingWindowManager, SPEC_SLIDING, "s"), _group(FullAttentionManager, SPEC_GLOBAL, "g")
    runner = _runner(storage_enabled=True, groups=[sliding, full])

    assert runner._get_attention_group_id_for_hybrid() == 1
    assert runner._get_sliding_window_group_id() == 0


def test_group_pickers_without_window_storage():
    sliding, full = _group(SlidingWindowManager, SPEC_SLIDING, "s"), _group(FullAttentionManager, SPEC_GLOBAL, "g")
    runner = _runner(storage_enabled=False, groups=[sliding, full])

    # Legacy behavior: single-table view, group 0, no sliding accessor.
    assert runner._get_attention_group_id_for_hybrid() == 0
    assert runner._get_sliding_window_group_id() is None


def test_sliding_accessor_without_a_sliding_group():
    runner = _runner(storage_enabled=True, groups=[_group(FullAttentionManager, SPEC_GLOBAL, "g")])
    assert runner._get_sliding_window_group_id() is None


# --- window row/slot math --------------------------------------------------------


def test_trim_trailing_null_blocks():
    assert _trim_trailing_null_blocks([1, 2, 0, 0]) == [1, 2]
    assert _trim_trailing_null_blocks([0, 0]) == []
    assert _trim_trailing_null_blocks([]) == []
    assert _trim_trailing_null_blocks([1]) == [1]


def test_window_slot_ids_cover_the_scheduled_chunk():
    # Long context: only the retained window rows exist; the scheduled chunk's
    # positions map onto the tail rows of the window grid.
    bs, window = 128, 1024
    chunk_end = 8704  # context 8192 + chunk 512
    end_block = 68  # ceil(8704 / 128)
    first_kept = end_block - (window // bs + 1)  # 58
    rows = [1000 + i for i in range(window // bs + 1)]  # 9 retained rows

    positions = list(range(8192, chunk_end))
    slots = sliding_window_slot_ids(rows, positions, bs, chunk_end)

    assert len(slots) == len(positions)
    for pos, slot in zip(positions, slots):
        row = pos // bs - first_kept
        assert 0 <= row < len(rows)
        assert slot == rows[row] * bs + pos % bs


def test_window_slot_ids_pad_below_the_retained_window():
    bs, chunk_end = 128, 8704
    rows = [1000 + i for i in range(4)]  # far fewer rows than the window
    below_window = list(range(0, 128))
    slots = sliding_window_slot_ids(rows, below_window, bs, chunk_end)
    assert slots == [-1] * len(below_window)


def test_window_slot_ids_short_sequence_is_position_aligned():
    # A sequence shorter than the window retains every block: rows cover
    # absolute blocks 0..L-1, first_kept == 0.
    bs = 128
    chunk_end = 1000  # 8 blocks
    rows = [10, 11, 12, 13, 14, 15, 16, 17]
    positions = list(range(0, chunk_end))
    slots = sliding_window_slot_ids(rows, positions, bs, chunk_end)
    for pos, slot in zip(positions, slots):
        assert slot == rows[pos // bs] * bs + pos % bs


def test_window_slot_ids_empty_rows_pad_everything():
    assert sliding_window_slot_ids([], [5, 6, 7], 128, 1000) == [-1, -1, -1]


def test_window_slot_ids_custom_pad():
    assert sliding_window_slot_ids([], [1], 128, 256, pad_slot_id=999) == [999]
