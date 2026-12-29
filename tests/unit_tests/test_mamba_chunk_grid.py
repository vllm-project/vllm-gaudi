# SPDX-License-Identifier: Apache-2.0
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


class _PastAlignmentCheck(Exception):
    """Raised by the stub where the runner starts building the chunk grid."""


class _BlockTable:

    @property
    def block_tables(self):
        raise _PastAlignmentCheck


def _kv_cache_config(mamba_type):
    from vllm.v1.kv_cache_interface import MambaSpec

    spec = MambaSpec(block_size=1152, shapes=((1, ), ), dtypes=(torch.float32, ), mamba_type=mamba_type)
    attention = object()
    return SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_specs={"layer": s}) for s in (attention, spec)])


@pytest.mark.parametrize("layer, expected", [("gdn", _PastAlignmentCheck), ("mamba2", AssertionError)])
def test_prefill_resume_off_the_chunk_grid(layer, expected):
    """The encoder cap stops a prefill at token 16, off the 128-token chunk grid.
    Classify the model from the real HPU layer class, then run the real
    _form_prefill_batch on a stub runner for the resumed prefill: GDN must get
    past the chunk-alignment assert to the grid build, and MambaMixer2, which
    reads the grid, must still trip it."""
    from vllm_gaudi.models.qwen3_5 import HPUGatedDeltaNetAttention
    from vllm_gaudi.ops.hpu_mamba_mixer2 import HPUMambaMixer2
    from vllm_gaudi.v1.worker.hpu_model_runner import BatchContents, HPUModelRunner, mamba_reads_chunk_grid

    layer_cls = {"gdn": HPUGatedDeltaNetAttention, "mamba2": HPUMambaMixer2}[layer]
    context_len, query_len = 16, 1136
    runner = MagicMock(spec=HPUModelRunner)
    runner.profiler = SimpleNamespace(enabled=False)
    runner.attn_block_size = runner.block_size = 128
    runner.interleaved_sliding_window = runner.uses_mrope = runner.use_merged_prefill = False
    runner.logits_rounding = 1
    runner.get_dp_padding = lambda n: 0
    runner._get_prompt_bucketing_fn = lambda: lambda q, c: (1, -(-max(q) // 128) * 128, max(c + [1]))
    runner.num_mamba_like_layers = 1
    runner.pin_memory = False
    runner.mamba_chunk_size = 128
    runner.mamba_split_prefill_graph = False
    runner.cache_config = SimpleNamespace(mamba_block_size=1152)
    runner.use_prefix_caching = True
    runner._mamba_reads_chunk_grid = mamba_reads_chunk_grid(_kv_cache_config(layer_cls.mamba_type.fget(None)))
    runner.input_batch = SimpleNamespace(req_id_to_index={"req": 0},
                                         num_computed_tokens_cpu=[context_len],
                                         block_table=_BlockTable())
    contents = BatchContents(req_ids=["req"],
                             token_ids=[[1] * query_len],
                             context_lens=[context_len],
                             prompt_lens=[context_len + query_len],
                             blocks=[list(range(16))],
                             logits_positions=[[query_len - 1]])
    with pytest.raises(expected):
        HPUModelRunner._form_prefill_batch(runner, contents)


@pytest.mark.parametrize("checkpoint, first_block", [((1152, 42), 42), (None, 0)])
def test_prefill_writes_the_checkpoint_state_to_its_block(checkpoint, first_block):
    """A 1300-token prompt in one chunk crosses the block boundary at token 1152. With a checkpoint, the state there
    goes to the block the scheduler reserved outside the block table, whose own column 0 is the null block."""
    from vllm_gaudi.v1.worker.hpu_model_runner import BatchContents, HPUModelRunner

    query_len, pad = 1300, 99
    table = torch.tensor([[0, 5, 6]], dtype=torch.int32)
    block_table = MagicMock(block_tables=[None])
    block_table.__getitem__.return_value = SimpleNamespace(get_cpu_tensor=lambda: table)
    runner = MagicMock(spec=HPUModelRunner)
    runner.profiler = SimpleNamespace(enabled=False)
    runner.attn_block_size = runner.block_size = 128
    runner.interleaved_sliding_window = runner.uses_mrope = runner.use_merged_prefill = False
    runner._mamba_spec_decode = False
    runner.logits_rounding = 1
    runner.get_dp_padding = lambda n: 0
    runner._get_prompt_bucketing_fn = lambda: lambda q, c: (1, -(-max(q) // 128) * 128, max(c + [1]))
    runner.num_mamba_like_layers = 1
    runner.pin_memory = False
    runner.device = "cpu"
    runner.dtype = torch.float32
    runner.mamba_chunk_size = 128
    runner.mamba_split_prefill_graph = False
    runner.cache_config = SimpleNamespace(mamba_block_size=1152)
    runner.use_prefix_caching = runner._mamba_reads_chunk_grid = True
    runner._MAMBA_PAD_BLOCK_ID = pad
    runner._PAD_BLOCK_ID = runner._PAD_SLOT_ID = 0
    runner._gemma4_mm_prefix = False
    runner._mamba_prefill_checkpoints = checkpoint and {0: {"req": checkpoint}}
    runner._redirect_mamba_prefill_checkpoint = partial(HPUModelRunner._redirect_mamba_prefill_checkpoint, runner)
    runner.prepare_mamba_state_idxs.return_value = torch.zeros((1, 1), dtype=torch.int32)
    runner.input_batch = SimpleNamespace(req_id_to_index={"req": 0},
                                         num_computed_tokens_cpu=[0],
                                         block_table=block_table)
    contents = BatchContents(req_ids=["req"],
                             token_ids=[[1] * query_len],
                             context_lens=[0],
                             prompt_lens=[query_len],
                             blocks=[list(range(11))],
                             logits_positions=[[query_len - 1]])
    metadata = HPUModelRunner._form_prefill_batch(runner, contents).attn_metadata[0]

    # Column 0 at token 1152 (chunk 8), column 1 at the end of the prompt (the last chunk).
    assert metadata.blocks_caching_range[0].tolist()[:2] == [first_block, 5]
    assert metadata.seqlens_offsets_for_blocks.tolist()[:2] == [1152, query_len]
    mapping = metadata.mamba_chunks_to_block_mapping[0].tolist()
    assert (mapping[8], mapping[-1]) == (first_block, 5)
    assert set(mapping[:8] + mapping[9:-1]) == {pad}
