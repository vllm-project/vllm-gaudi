# SPDX-License-Identifier: Apache-2.0
"""HPUScheduler holds a step's drafts until the step's output is processed under pipeline parallelism.

With pipeline parallelism the engine (EngineCore.step_with_batch_queue + post_step) takes the drafts of step N
right after scheduling the next batch, while step N's output is still queued. The tests drive the scheduler in
that order.
"""
import inspect

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

BLOCK_SIZE = 16
PROMPT_LEN = 10


def _make_scheduler(scheduler_cls, pipeline_parallel_size=2, max_num_batched_tokens=64):
    model_config = ModelConfig(model="facebook/opt-125m", dtype="float16", seed=42, max_model_len=1024)
    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(max_num_seqs=16,
                                         max_num_batched_tokens=max_num_batched_tokens,
                                         max_model_len=1024,
                                         async_scheduling=False,
                                         is_encoder_decoder=False),
        cache_config=CacheConfig(block_size=BLOCK_SIZE, gpu_memory_utilization=0.9, enable_prefix_caching=False),
        parallel_config=ParallelConfig(pipeline_parallel_size=pipeline_parallel_size),
        speculative_config=SpeculativeConfig(model="ngram", num_speculative_tokens=1),
    )
    num_blocks = 1000
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({
                "layer":
                FullAttentionManager.layer_config(
                    AttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32))
            })
        ],
    )
    return scheduler_cls(vllm_config=vllm_config,
                         kv_cache_config=kv_cache_config,
                         collect_stats=True,
                         structured_output_manager=StructuredOutputManager(vllm_config),
                         block_size=BLOCK_SIZE)


def _add_request(scheduler, max_tokens=50, prompt_len=PROMPT_LEN):
    sampling_params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    kwargs = dict(request_id="r0",
                  prompt_token_ids=list(range(prompt_len)),
                  sampling_params=sampling_params,
                  pooling_params=None,
                  mm_features=None)
    if "eos_token_id" in inspect.signature(Request).parameters:
        kwargs["eos_token_id"] = None
    request = Request(**kwargs)
    scheduler.add_request(request)
    return request


def _new_token_ids(scheduler_output, req_id):
    cached = scheduler_output.scheduled_cached_reqs
    return cached.new_token_ids[cached.req_ids.index(req_id)]


def _prefill_then_schedule_decode(scheduler):
    """Run the prefill (samples 100) and schedule decode step N; return the request and step N's output."""
    request = _add_request(scheduler)
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[100]]))
    step_n = scheduler.schedule()
    assert step_n.num_scheduled_tokens == {"r0": 1}
    assert _new_token_ids(step_n, "r0") == [100]
    return request, step_n


def test_upstream_scheduler_schedules_a_draft_only_step():
    """Negative control: given the drafts while step N is in flight, upstream's scheduler sends only the draft."""
    scheduler = _make_scheduler(Scheduler)
    _, _ = _prefill_then_schedule_decode(scheduler)
    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[7]]))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"r0": 1}
    assert step.scheduled_spec_decode_tokens == {"r0": [7]}
    assert _new_token_ids(step, "r0") == []


def test_drafts_of_an_in_flight_step_wait_for_its_output():
    scheduler = _make_scheduler(HPUScheduler)
    request, step_n = _prefill_then_schedule_decode(scheduler)

    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[7]]))
    assert request.spec_token_ids == []
    # The next batch, scheduled while step N is in flight, does not include the request.
    assert "r0" not in scheduler.schedule().num_scheduled_tokens

    scheduler.update_from_output(step_n, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[101]]))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"r0": 2}
    assert step.scheduled_spec_decode_tokens == {"r0": [7]}
    assert _new_token_ids(step, "r0") == [101]
    assert not scheduler._deferred_drafts


def test_drafts_taken_after_the_output_apply_at_once():
    scheduler = _make_scheduler(HPUScheduler)
    _, step_n = _prefill_then_schedule_decode(scheduler)
    scheduler.update_from_output(step_n, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[101]]))
    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[7]]))
    assert not scheduler._deferred_drafts
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"r0": 2}
    assert _new_token_ids(step, "r0") == [101]


def test_deferred_drafts_of_a_request_that_finishes_are_dropped():
    scheduler = _make_scheduler(HPUScheduler)
    request = _add_request(scheduler, max_tokens=2)
    prefill = scheduler.schedule()
    scheduler.update_from_output(prefill, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[100]]))
    step_n = scheduler.schedule()
    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[7]]))
    scheduler.update_from_output(step_n, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[101]]))
    assert request.is_finished()
    assert not scheduler._deferred_drafts


def test_drafts_wait_for_the_last_prefill_chunk_when_an_older_chunk_finishes_first():
    """PP=3: both prefill chunks are in flight when the drafts arrive, and the first chunk's output comes first."""
    scheduler = _make_scheduler(HPUScheduler, pipeline_parallel_size=3, max_num_batched_tokens=16)
    request = _add_request(scheduler, prompt_len=24)
    first_chunk = scheduler.schedule()
    last_chunk = scheduler.schedule()
    assert first_chunk.num_scheduled_tokens == {"r0": 16}
    assert last_chunk.num_scheduled_tokens == {"r0": 8}

    scheduler.update_draft_token_ids(DraftTokenIds(["r0"], [[7]]))
    scheduler.update_from_output(first_chunk, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[]]))
    assert request.spec_token_ids == []
    assert "r0" not in scheduler.schedule().num_scheduled_tokens

    scheduler.update_from_output(last_chunk, ModelRunnerOutput(req_ids=["r0"], sampled_token_ids=[[100]]))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"r0": 2}
    assert step.scheduled_spec_decode_tokens == {"r0": [7]}
    assert _new_token_ids(step, "r0") == [100]
    assert not scheduler._deferred_drafts


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_drafts_are_deferred_only_with_pipeline_parallelism(pipeline_parallel_size):
    scheduler = _make_scheduler(HPUScheduler, pipeline_parallel_size=pipeline_parallel_size)
    assert scheduler._defer_drafts is (pipeline_parallel_size > 1)
