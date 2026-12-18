# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Mamba2 speculative-decoding state indices of HPUModelRunner.

With K speculative tokens every request owns 1 + K mamba state blocks per cache
group. A decode step resumes from block num_accepted - 1 of the request's
previous step and writes the state after query token t to block t.
"""

import types

import pytest
import torch
import habana_frameworks.torch  # noqa: F401

from vllm.sampling_params import SamplingParams
from vllm.utils.platform_utils import is_pin_memory_available

from vllm_gaudi.v1.worker.hpu_input_batch import CachedRequestState, InputBatch
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

NUM_SPEC = 1
MAX_MODEL_LEN = 1024
ATTN_BLOCK_SIZE = 16
PAD_BLOCK_ID = 99


def _make_request(req_id: str, mamba_blocks: list[int]) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[0] * 4,
        sampling_params=SamplingParams(),
        pooling_params=None,
        mm_features=[],
        block_ids=([40, 41], mamba_blocks),
        generator=None,
        num_computed_tokens=4,
        output_token_ids=[],
    )


def _make_input_batch(max_num_blocks_per_req=None) -> InputBatch:
    # Group 0: attention. Group 1: mamba without prefix caching, whose block
    # size is max_model_len (one state block per request without spec decode).
    return InputBatch(
        max_num_reqs=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=1024,
        device=torch.device("hpu"),
        pin_memory=is_pin_memory_available(),
        vocab_size=1024,
        block_sizes=[ATTN_BLOCK_SIZE, MAX_MODEL_LEN],
        kernel_block_sizes=[ATTN_BLOCK_SIZE, MAX_MODEL_LEN],
        max_num_blocks_per_req=max_num_blocks_per_req,
    )


def _make_runner_stub(requests: list[CachedRequestState]):
    batch = _make_input_batch(max_num_blocks_per_req=[MAX_MODEL_LEN // ATTN_BLOCK_SIZE, 1 + NUM_SPEC])
    for req in requests:
        batch.add_request(req)
    runner = types.SimpleNamespace(input_batch=batch,
                                   _mamba_num_accepted={},
                                   _compact_gdn_group_ids=set(),
                                   _mamba_spec_group_ids=frozenset({1}),
                                   _MAMBA_PAD_BLOCK_ID=PAD_BLOCK_ID)
    runner.prepare_mamba_state_idxs = types.MethodType(HPUModelRunner.prepare_mamba_state_idxs, runner)
    return runner


def test_mamba_rows_hold_one_block_per_speculative_position():
    """The scheduler gives a mamba group 1 + K blocks per request."""
    with pytest.raises(ValueError):
        _make_input_batch().add_request(_make_request("a", [1, 2]))
    batch = _make_input_batch(max_num_blocks_per_req=[MAX_MODEL_LEN // ATTN_BLOCK_SIZE, 1 + NUM_SPEC])
    batch.add_request(_make_request("a", [1, 2]))
    assert batch.block_table[1].get_cpu_tensor()[0, :2].tolist() == [1, 2]


def test_spec_decode_resumes_from_last_accepted_slot():
    runner = _make_runner_stub([_make_request("a", [1, 2]), _make_request("b", [3, 4]), _make_request("c", [5, 6])])
    # "a" accepted its draft, "b" did not, "c" has not decoded yet.
    runner._mamba_num_accepted.update({"a": 2, "b": 1})

    load, store, conv_offsets = HPUModelRunner._prepare_mamba_spec_decode_idxs(runner, [0, 1, 2],
                                                                               target_bs=4,
                                                                               num_tokens=1 + NUM_SPEC)

    assert load.shape == (2, 4) and store.shape == (2, 4, 1 + NUM_SPEC)
    assert load[1].tolist() == [2, 3, 5, PAD_BLOCK_ID]
    assert store[1].tolist() == [[1, 2], [3, 4], [5, 6], [PAD_BLOCK_ID, PAD_BLOCK_ID]]
    assert conv_offsets.tolist() == [1, 0, 0, 0]


@pytest.mark.parametrize("num_computed_a, expected_a", [(6, 2), (5, 1), (3, 1), (9, 2)],
                         ids=["accepted", "rejected", "rollback", "clamped"])
def test_earlier_pp_stage_resumes_from_last_accepted_slot(num_computed_a, expected_a):
    """An earlier pipeline stage settles the accepted count of a decode step when the request is next scheduled,
    which can be after a step of another batch. A KV-load rollback resumes from slot 0."""
    runner = _make_runner_stub([_make_request("a", [1, 2]), _make_request("b", [3, 4]), _make_request("c", [5, 6])])
    runner._mamba_state_col, runner._pp_mamba_pending = {}, {}
    for name in ("_pp_record_mamba_spec_step", "_pp_settle_mamba_spec_steps"):
        setattr(runner, name, types.MethodType(getattr(HPUModelRunner, name), runner))
    # "a" and "b" decode 4 known tokens and one draft each; "c" runs a prefill chunk.
    runner._mamba_num_accepted["c"] = 2
    num_scheduled, drafts = dict(a=2, b=2, c=3), dict(a=[7], b=[8])
    step = types.SimpleNamespace(num_scheduled_tokens=num_scheduled, scheduled_spec_decode_tokens=drafts)
    runner._pp_record_mamba_spec_step(step, num_decodes=2, num_reqs=3)
    assert runner._pp_mamba_pending == {"a": (5, 2), "b": (5, 2)}

    def scheduled(**num_computed):
        cached = types.SimpleNamespace(req_ids=list(num_computed), num_computed_tokens=list(num_computed.values()))
        return types.SimpleNamespace(scheduled_cached_reqs=cached)

    runner._pp_settle_mamba_spec_steps(scheduled())
    assert set(runner._pp_mamba_pending) == {"a", "b"}
    runner._pp_settle_mamba_spec_steps(scheduled(a=num_computed_a, b=5))

    assert runner._mamba_num_accepted == {"a": expected_a, "b": 1, "c": 1}
    assert runner._pp_mamba_pending == {}
    load, _, conv_offsets = HPUModelRunner._prepare_mamba_spec_decode_idxs(runner, [0, 1, 2],
                                                                           target_bs=4,
                                                                           num_tokens=1 + NUM_SPEC)
    # Slot k of "a" is block k + 1.
    assert load[1].tolist() == [expected_a, 3, 5, PAD_BLOCK_ID]
    assert conv_offsets.tolist() == [expected_a - 1, 0, 0, 0]


@pytest.mark.parametrize("pp, mamba_layers, mamba_spec_decode, prefix_caching, refused", [
    (2, 4, True, False, False),
    (2, 0, False, False, False),
    (1, 4, False, True, False),
    (2, 4, False, False, True),
    (2, 4, True, True, True),
])
def test_pp_spec_decode_refuses_recurrent_layers_earlier_stages_cannot_rewind(pp, mamba_layers, mamba_spec_decode,
                                                                              prefix_caching, refused):
    runner = types.SimpleNamespace(parallel_config=types.SimpleNamespace(pipeline_parallel_size=pp),
                                   speculative_config=types.SimpleNamespace(num_speculative_tokens=NUM_SPEC),
                                   num_mamba_like_layers=mamba_layers,
                                   _mamba_spec_decode=mamba_spec_decode,
                                   use_prefix_caching=prefix_caching)
    if not refused:
        HPUModelRunner._check_pp_spec_decode_recurrent_layers(runner)
        return
    with pytest.raises(NotImplementedError, match="all Mamba2 and prefix caching is off"):
        HPUModelRunner._check_pp_spec_decode_recurrent_layers(runner)


def test_step_without_drafts_still_resumes_from_last_accepted_slot():
    """A step that schedules no drafts must not fall back to slot 0."""
    runner = _make_runner_stub([_make_request("a", [1, 2]), _make_request("b", [3, 4])])
    runner._mamba_num_accepted.update({"a": 2, "b": 1})

    load, store, conv_offsets = HPUModelRunner._prepare_mamba_spec_decode_idxs(runner, [0, 1],
                                                                               target_bs=2,
                                                                               num_tokens=1)

    assert load[1].tolist() == [2, 3]
    assert store[1].tolist() == [[1], [3]]
    assert conv_offsets.tolist() == [1, 0]


def test_async_load_slots_follow_the_device_accepted_counts():
    """Async scheduling knows the last step's accepted tokens only on the device;
    the load slots and conv offsets must match the synchronous ones."""
    runner = _make_runner_stub([_make_request("a", [1, 2]), _make_request("b", [3, 4]), _make_request("c", [5, 6])])
    runner._mamba_num_accepted.update({"a": 2, "b": 1})
    runner.speculative_config = types.SimpleNamespace(num_speculative_tokens=NUM_SPEC)
    runner.device = torch.device("hpu")
    sync_load, _, sync_conv_offsets = HPUModelRunner._prepare_mamba_spec_decode_idxs(runner, [0, 1, 2],
                                                                                     target_bs=4,
                                                                                     num_tokens=1 + NUM_SPEC)

    num_valid = torch.tensor([2, 1, 1, 1], dtype=torch.int32, device="hpu")
    load, conv_offsets = HPUModelRunner._async_mamba_spec_load_idxs(runner, [0, 1, 2], 4, num_valid)

    assert load.cpu().tolist() == sync_load.tolist()
    assert conv_offsets.cpu().tolist() == sync_conv_offsets.tolist()


def _dummy_step(max_num_tokens: int, batch_size: int) -> tuple[dict, dict]:
    """The scheduled tokens and drafts of the warmup's dummy decode step with one draft per request."""
    runner = types.SimpleNamespace(max_num_tokens=max_num_tokens,
                                   use_contiguous_pa=False,
                                   attn_block_size=128,
                                   max_model_len=32768,
                                   speculative_config=types.SimpleNamespace(num_speculative_tokens=NUM_SPEC,
                                                                            method="eagle"))
    for name in ("_generate_seq_lengths", "_prepare_dummy_scenario"):
        setattr(runner, name, types.MethodType(getattr(HPUModelRunner, name), runner))

    def add(requests, num_scheduled_tokens, num_computed_tokens, total_tokens, scheduled_tokens, is_prompt, block_id):
        requests.append(types.SimpleNamespace(req_id=f"r{len(requests)}"))
        num_scheduled_tokens[requests[-1].req_id] = scheduled_tokens

    step: dict = {}
    runner._add_dummy_request = add
    runner._execute_dummy_scenario = lambda requests, scheduled, spec_decode_tokens=None: step.update(
        scheduled=scheduled, drafts=spec_decode_tokens)
    runner._prepare_dummy_scenario(None, (batch_size, 1, 8 * batch_size), decode_num_tokens=1 + NUM_SPEC)
    return step["scheduled"], step["drafts"]


def test_spec_decode_warmup_step_fits_max_num_batched_tokens():
    """A step schedules at most max_num_batched_tokens: with 256 of them, 200 requests leave room for 56 drafts,
    as the scheduler would give; the padded step keeps 1 + K tokens per request, the shape the warmup compiles."""
    scheduled, drafts = _dummy_step(256, 200)
    assert len(scheduled) == 200 and sum(scheduled.values()) == 256
    assert len(drafts) == 56 and all(len(d) == NUM_SPEC for d in drafts.values())
    # A budget that fits every draft keeps the step as it was.
    scheduled, drafts = _dummy_step(4096, 200)
    assert sum(scheduled.values()) == 200 * (1 + NUM_SPEC) and len(drafts) == 200


def _dummy_lengths(method: str, num_spec: int, blocks_per_request: int) -> list[tuple[int, int]]:
    """(num_computed_tokens, scheduled tokens) of each request of the warmup's dummy decode step with drafts."""
    runner = types.SimpleNamespace(max_num_tokens=4096,
                                   use_contiguous_pa=False,
                                   attn_block_size=128,
                                   max_model_len=1024,
                                   speculative_config=types.SimpleNamespace(num_speculative_tokens=num_spec,
                                                                            method=method))
    for name in ("_generate_seq_lengths", "_prepare_dummy_scenario"):
        setattr(runner, name, types.MethodType(getattr(HPUModelRunner, name), runner))
    lengths = []

    def add(requests, num_scheduled_tokens, num_computed_tokens, total_tokens, scheduled_tokens, is_prompt, block_id):
        requests.append(types.SimpleNamespace(req_id=f"r{len(requests)}"))
        lengths.append((num_computed_tokens, scheduled_tokens))

    runner._add_dummy_request = add
    runner._execute_dummy_scenario = lambda requests, scheduled, spec_decode_tokens=None: None
    runner._prepare_dummy_scenario(None, (2, 1, 2 * blocks_per_request * (1 + num_spec)),
                                   decode_num_tokens=1 + num_spec)
    return lengths


@pytest.mark.parametrize("method", ["ngram", "eagle"])
def test_spec_decode_warmup_drafts_stay_within_max_model_len(method):
    """Requests of a decode bucket that covers max_model_len start at its end, and their drafts must still fit:
    the input batch rejects drafts past max_model_len. Only EAGLE-style drafters reserve that room up front."""
    for num_computed, num_scheduled in _dummy_lengths(method, 3, blocks_per_request=8):
        assert num_computed + num_scheduled <= 1024
    # Requests that fit keep their length, so the step keeps its shape.
    assert _dummy_lengths("ngram", 3, blocks_per_request=4) == [(511, 4), (511, 4)]


def test_spec_decode_warmup_skips_shapes_without_room_for_a_draft():
    """256 requests of 1 + K tokens cannot occur with 256 tokens a step: each request takes at least one."""
    calls = []
    runner = types.SimpleNamespace(max_num_tokens=256,
                                   use_contiguous_pa=False,
                                   speculative_config=types.SimpleNamespace(num_speculative_tokens=NUM_SPEC),
                                   bucketing_manager=types.SimpleNamespace(seed_decode_buckets=[(128, 1, 0), (256, 1,
                                                                                                              0)]))
    runner._prepare_dummy_scenario = lambda prompt_cfg, decode_cfg, decode_num_tokens=1: calls.append(
        (decode_cfg[0], decode_num_tokens))
    HPUModelRunner._warmup_mamba_spec_decode_bucket(runner, (512, 1, 4096))
    assert calls == []
    HPUModelRunner._warmup_mamba_spec_decode_bucket(runner, (256, 1, 4096))
    assert calls == [(256, 1), (128, 1 + NUM_SPEC)]
