# SPDX-License-Identifier: Apache-2.0
"""The dummy prefills a DP rank runs to match the other ranks must not touch any request's mamba/GDN state.

They run the real _form_prefill_batch on a stub runner (as test_mamba_chunk_grid.py does): the dummy request id is in
no input batch, so it must get the pad state slots and no initial state, as the padding rows past the requests do.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

PAD = 10  # _MAMBA_PAD_BLOCK_ID: num_blocks, the dead pad row of the state tensors
REAL_BLOCKS = [5, 6, 7, 8]  # the real request's block table row, in both groups


class _Table:

    def __init__(self, row):
        self._cpu = torch.tensor([row], dtype=torch.int32)

    def get_cpu_tensor(self):
        return self._cpu


class _BlockTable:

    def __init__(self, num_groups):
        self.block_tables = [_Table(REAL_BLOCKS) for _ in range(num_groups)]

    def __getitem__(self, group_idx):
        return self.block_tables[group_idx]


def _runner(monkeypatch, batch_size, prefix_caching=False, compact_gdn=False):
    import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    # Keep the inputs on the host, where the test reads them.
    monkeypatch.setattr(hpu_model_runner,
                        "async_h2d_copy",
                        lambda src, dest_tensor=None, dtype=None, device=None: torch.as_tensor(src, dtype=dtype))
    runner = MagicMock(spec=HPUModelRunner)
    runner.profiler = SimpleNamespace(enabled=False)
    runner.attn_block_size = runner.block_size = 128
    runner.interleaved_sliding_window = runner.uses_mrope = runner.use_merged_prefill = False
    runner._gemma4_mm_prefix = False
    runner.logits_rounding = 1
    runner.get_dp_padding = lambda n: 0
    runner._get_prompt_bucketing_fn = lambda: lambda q, c: (batch_size, 128, max(c + [1]))
    runner.num_mamba_like_layers = 1
    runner.pin_memory = False
    runner.dtype = torch.float32
    runner.device = "cpu"
    runner.mamba_chunk_size = 128
    runner.mamba_split_prefill_graph = False
    runner.cache_config = SimpleNamespace(mamba_block_size=128)
    runner.use_prefix_caching = prefix_caching
    runner._mamba_reads_chunk_grid = True
    runner._mamba_spec_decode = False
    runner._MAMBA_PAD_BLOCK_ID = PAD
    # Group 1 holds the mamba/GDN state. A compact GDN request uses tensor row base_slot * groups + offset + 1.
    runner._compact_gdn_group_ids = {1} if compact_gdn else set()
    runner._compact_gdn_group_offset = {1: 0}
    runner._num_gdn_groups = 1
    runner._gdn_req_to_base_slot = {"req": 3}
    runner.input_batch = SimpleNamespace(req_id_to_index={"req": 0},
                                         req_ids=["req"],
                                         num_computed_tokens_cpu=[128],
                                         block_table=_BlockTable(num_groups=2))
    runner.prepare_mamba_state_idxs = HPUModelRunner.prepare_mamba_state_idxs.__get__(runner)
    runner._form_prefill_batch = HPUModelRunner._form_prefill_batch.__get__(runner)
    return runner


def _real_request_contents(req_ids):
    from vllm_gaudi.v1.worker.hpu_model_runner import BatchContents

    num = len(req_ids)
    return BatchContents(req_ids=req_ids,
                         token_ids=[[1] * 64, [2] * 128][:num],
                         context_lens=[128, 0][:num],
                         blocks=[REAL_BLOCKS, [0]][:num],
                         logits_positions=[[63], [127]][:num])


@pytest.mark.parametrize("prefix_caching, compact_gdn", [(False, False), (False, True), (True, False)])
def test_dp_dummy_prefill_uses_the_pad_state(monkeypatch, prefix_caching, compact_gdn):
    """The dummy prefill gets the pad state slots and no initial state, whatever request sits in the input batch."""
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    runner = _runner(monkeypatch, 1, prefix_caching, compact_gdn)
    [batch] = HPUModelRunner._create_dummy_prefill_batch_contents(runner, 1)

    md = batch.attn_metadata[0]
    pad = -1 if compact_gdn else PAD
    assert md.load_indices_tensor[1].tolist() == md.store_indices_tensor[1].tolist() == [pad]
    assert md.has_initial_states_p.tolist() == [0]
    if prefix_caching:
        assert (md.blocks_caching_range == PAD).all()
        assert (md.mamba_chunks_to_block_mapping == PAD).all()


def test_dp_dummy_prefill_row_leaves_real_rows_unchanged(monkeypatch):
    """A real request's state slots and initial state are the same with and without a dummy row after it."""
    from vllm_gaudi.v1.worker.hpu_model_runner import DP_DUMMY_PREFILL_REQ_ID

    runner = _runner(monkeypatch, 2)
    alone = runner._form_prefill_batch(_real_request_contents(["req"])).attn_metadata[0]
    mixed = runner._form_prefill_batch(_real_request_contents(["req", DP_DUMMY_PREFILL_REQ_ID])).attn_metadata[0]

    for md in (alone, mixed):
        assert md.load_indices_tensor[1].tolist() == md.store_indices_tensor[1].tolist() == [REAL_BLOCKS[0], PAD]
        assert md.has_initial_states_p.tolist() == [1, 0]
