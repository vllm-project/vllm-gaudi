# SPDX-License-Identifier: Apache-2.0
"""The dummy decode a DP rank runs to match the other ranks must not touch any request's mamba/GDN state.

A rank runs it when it has prefills but no decodes, so input batch row 0 is a real request (often one in the middle of
a chunked prefill). The real _create_dummy_decode_input_data and _create_decode_input_data run on a stub runner with
the attributes the decode inputs read (a real runner needs an HPU), and the dummy row must get the pad state slots.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

PAD = 10  # _MAMBA_PAD_BLOCK_ID: num_blocks, the dead pad row of the state tensors
REAL_BLOCKS = [5, 6, 7, 8]  # input batch row 0: a real request's block table row, in both groups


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


def _runner(monkeypatch, prefix_caching=False, compact_gdn=False, spec_decode=False):
    import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    # Keep the inputs on the host, where the test reads them.
    monkeypatch.setattr(hpu_model_runner,
                        "async_h2d_copy",
                        lambda src, dest_tensor=None, dtype=None, device=None: torch.as_tensor(src, dtype=dtype))
    runner = MagicMock(spec=HPUModelRunner)
    runner.attn_block_size = runner.block_size = 128
    runner.bucketing_manager = SimpleNamespace(find_decode_bucket=lambda bs, blocks, seek=False: (1, 1, blocks))
    runner.get_dp_padding = lambda n: 0
    runner.positions_cpu = torch.zeros(16, dtype=torch.int64)
    runner.input_ids_cpu = torch.zeros(16, dtype=torch.int32)
    runner.uses_mrope = runner.use_contiguous_pa = False
    runner.interleaved_sliding_window = runner.model_has_chunked_attention = False
    runner.use_async_spec_decode = runner.use_async_scheduling = False
    runner.dsa_index_topk = None
    runner.model_config = SimpleNamespace(dtype=torch.bfloat16)
    runner._PAD_BLOCK_ID = PAD
    runner._PAD_SLOT_ID = PAD * 128
    runner._dummy_num_blocks = 4
    runner._resolve_block = lambda block_id: block_id
    runner.pin_memory = False
    runner.device = "cpu"
    runner.num_mamba_like_layers = 1
    runner.cache_config = SimpleNamespace(mamba_block_size=128)
    runner.use_prefix_caching = prefix_caching
    runner._MAMBA_PAD_BLOCK_ID = PAD
    runner._mamba_spec_decode = spec_decode
    runner._mamba_spec_group_ids = {1}
    runner._mamba_num_accepted = {"req": 2}
    # Group 1 holds the mamba/GDN state. A compact GDN request uses tensor row base_slot * groups + offset + 1.
    runner._compact_gdn_group_ids = {1} if compact_gdn else set()
    runner._compact_gdn_group_offset = {1: 0}
    runner._num_gdn_groups = 1
    runner._gdn_req_to_base_slot = {"req": 3}
    runner.input_batch = SimpleNamespace(req_ids=["req"], block_table=_BlockTable(num_groups=2))
    for name in ("_create_dummy_decode_input_data", "_create_decode_input_data", "prepare_mamba_state_idxs",
                 "_prepare_mamba_spec_decode_idxs", "_async_spec_shift_active", "get_habana_paged_attn_buffers"):
        setattr(runner, name, getattr(HPUModelRunner, name).__get__(runner))
    return runner


def _state_ids(md, spec_decode):
    ids = [md.load_indices_tensor[1].tolist(), md.store_indices_tensor[1].tolist()]
    if spec_decode:
        ids += [md.mamba_spec_load_indices[1].tolist(), md.mamba_spec_store_indices[1].flatten().tolist()]
    return ids


@pytest.mark.parametrize("prefix_caching, compact_gdn, spec_decode", [(False, False, False), (False, True, False),
                                                                      (True, False, False), (False, False, True)])
def test_dp_dummy_decode_uses_the_pad_state(monkeypatch, prefix_caching, compact_gdn, spec_decode):
    """The dummy decode gets the pad state slots, not those of the real request in input batch row 0."""
    runner = _runner(monkeypatch, prefix_caching, compact_gdn, spec_decode)

    md = runner._create_dummy_decode_input_data().attn_metadata

    pad = -1 if compact_gdn else PAD
    assert _state_ids(md, spec_decode) == [[pad]] * (4 if spec_decode else 2)


def test_real_decode_keeps_its_state_slots(monkeypatch):
    """A real decode of the same request still gets its own state slot."""
    runner = _runner(monkeypatch)
    block_table = runner.input_batch.block_table[0].get_cpu_tensor()

    md = runner._create_decode_input_data(1, [1], np.array([128]), block_table).attn_metadata

    assert _state_ids(md, False) == [[REAL_BLOCKS[0]], [REAL_BLOCKS[0]]]
