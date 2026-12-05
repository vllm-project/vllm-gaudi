# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from collections.abc import Sequence
from typing import Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import habana_frameworks.torch  # noqa: F401

from vllm.config.reasoning import ReasoningConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.platform_utils import is_pin_memory_available
from vllm_gaudi.v1._vendored._compat import make_tensor_with_pad
from vllm.v1.pool.metadata import PoolingMetadata
from vllm_gaudi.v1._vendored.sample.logits_processor import LogitsProcessors
from vllm_gaudi.v1._vendored.sample.metadata import SamplingMetadata
from vllm_gaudi.v1._vendored.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.utils import CpuGpuBuffer
from vllm_gaudi.v1._vendored.worker.block_table import BlockTable, MultiGroupBlockTable
import vllm_gaudi.v1.worker.hpu_input_batch as hib_module
from vllm_gaudi.v1.worker.hpu_input_batch import InputBatch, CachedRequestState
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

VOCAB_SIZE = 1024
NUM_OUTPUT_TOKENS = 20
MAX_PROMPT_SIZE = 100
CUDA_DEVICES = ['hpu']
# The seeded-generator tests also run on CPU: the row keying does not depend on the device.
SAMPLING_DEVICES = ['cpu', 'hpu']
MAX_NUM_PROMPT_TOKENS = 64
THINK_START, THINK_END = 1000, 1001


def _compare_objs(obj1, obj2, skip: Sequence = ("logitsprocs", "batch_update_builder")):
    attrs = inspect.getmembers(obj1, lambda a: not (inspect.isroutine(a)))
    attr_names = set([a[0] for a in attrs if not (a[0].startswith('__') and a[0].endswith('__'))])
    for attr_name in attr_names:
        if attr_name in skip:
            continue

        a = getattr(obj1, attr_name)
        b = getattr(obj2, attr_name)

        is_same = False
        if isinstance(a, torch.Tensor):
            if a.numel() == 0 or b.numel() == 0:
                is_same = (a.numel() == 0 and b.numel() == 0)
            elif torch.allclose(a, b):
                is_same = True
        elif isinstance(a, np.ndarray):
            if np.allclose(a, b):
                is_same = True
        elif isinstance(a, MultiGroupBlockTable):
            for a_i, b_i in zip(a.block_tables, b.block_tables):
                _compare_objs(a_i, b_i)
            is_same = True
        elif isinstance(a, (BlockTable, SamplingMetadata, PoolingMetadata)):
            _compare_objs(a, b)
            is_same = True  # if we make it here must be same
        elif a == b:
            is_same = True
        elif isinstance(a, CpuGpuBuffer):
            is_same = np.allclose(a.np, b.np) and torch.allclose(a.gpu, b.gpu)
        assert is_same, f"Attribute {attr_name} is different"\
            f" in {obj1} and {obj2}: {a} != {b}"


def _remove_requests(input_batch: InputBatch, batch_size: int,
                     reqs: list[CachedRequestState]) -> tuple[set[str], set[int]]:
    """
    Remove some requests randomly from the batch and returns
    set of request removed
    """

    num_reqs_to_remove = np.random.randint(0, batch_size)
    req_indices_to_remove: set[int] = set()
    for _ in range(num_reqs_to_remove):
        req_index_to_remove = np.random.randint(0, batch_size)
        req_indices_to_remove.add(req_index_to_remove)

    req_ids_to_remove: set[str] = set()
    for index in req_indices_to_remove:
        input_batch.remove_request(reqs[index].req_id)
        req_ids_to_remove.add(reqs[index].req_id)
    return req_ids_to_remove, req_indices_to_remove


def _construct_expected_sampling_metadata(
    reqs: list[CachedRequestState],
    req_ids_retained: set[int],
    req_id_index_in_input_batch: dict[str, int],
    device: torch.device,
) -> SamplingMetadata:
    """
    Constructs and returns the expected SamplingMetadata for this
    batch.
    """
    num_reqs = len(req_ids_retained)
    output_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    prompt_token_ids: list[list[int]] = [list() for _ in range(num_reqs)]
    presence_penalties = [0.0 for _ in range(num_reqs)]
    frequency_penalties = [0.0 for _ in range(num_reqs)]
    repetition_penalties = [1.0 for _ in range(num_reqs)]
    top_k = [0 for _ in range(num_reqs)]
    top_p = [0.0 for _ in range(num_reqs)]
    temperature = [0.0 for _ in range(num_reqs)]
    min_tokens = {}
    logit_bias = [None] * num_reqs
    allowed_token_ids_mask = torch.zeros(num_reqs, VOCAB_SIZE, dtype=torch.bool, device=device)
    bad_words_token_ids = {}
    for req in reqs:
        if req.req_id not in req_ids_retained:
            continue
        index_in_input_batch = req_id_index_in_input_batch[req.req_id]
        if index_in_input_batch >= num_reqs:
            continue
        output_token_ids[index_in_input_batch] = req.output_token_ids
        prompt_token_ids[index_in_input_batch] = req.prompt_token_ids
        presence_penalties[index_in_input_batch] = req.sampling_params.presence_penalty
        frequency_penalties[index_in_input_batch] = (req.sampling_params.frequency_penalty)
        repetition_penalties[index_in_input_batch] = (req.sampling_params.repetition_penalty)
        top_k[index_in_input_batch] = req.sampling_params.top_k
        top_p[index_in_input_batch] = req.sampling_params.top_p
        temperature[index_in_input_batch] = req.sampling_params.temperature
        min_tokens[index_in_input_batch] = (req.sampling_params.min_tokens, req.sampling_params.all_stop_token_ids)
        logit_bias[index_in_input_batch] = req.sampling_params.logit_bias
        if req.sampling_params.allowed_token_ids:
            allowed_token_ids_mask[index_in_input_batch][req.sampling_params.allowed_token_ids] = True
        if req.sampling_params.bad_words_token_ids:
            bad_words_token_ids[index_in_input_batch] = req.sampling_params.bad_words_token_ids

    return SamplingMetadata(
        temperature=torch.tensor(temperature, dtype=torch.float, device=device),
        all_greedy=False,
        all_random=True,
        top_p=None if all(x == 1.0 for x in top_p) else torch.tensor(top_p, dtype=torch.float, device=device),
        top_k=None if all(x == 0 for x in top_k) else torch.tensor(top_k, dtype=torch.int, device=device),
        generators={},
        max_num_logprobs=0,
        prompt_token_ids=make_tensor_with_pad(
            prompt_token_ids,
            pad=VOCAB_SIZE,
            device=torch.device(device),
            dtype=torch.int64,
        ),
        frequency_penalties=torch.tensor(frequency_penalties, dtype=torch.float, device=device),
        presence_penalties=torch.tensor(presence_penalties, dtype=torch.float, device=device),
        repetition_penalties=torch.tensor(repetition_penalties, dtype=torch.float, device=device),
        output_token_ids=output_token_ids,
        no_penalties=(all(x == 0 for x in presence_penalties) and all(x == 0 for x in frequency_penalties)
                      and all(x == 1 for x in repetition_penalties)),
        allowed_token_ids_mask=allowed_token_ids_mask,
        bad_words_token_ids=bad_words_token_ids,
        logitsprocs=LogitsProcessors(),
    )


def _create_sampling_params():
    return SamplingParams(
        top_k=np.random.randint(1, 10),
        top_p=np.random.uniform(0.0, 1.0),
        min_p=np.random.uniform(0.0, 1.0),
        presence_penalty=np.random.uniform(-2.0, 2.0),
        repetition_penalty=np.random.uniform(0.0, 2.0),
        frequency_penalty=np.random.uniform(-2.0, 2.0),
        min_tokens=np.random.randint(1, 10),
        stop_token_ids=[np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(10))],
        logit_bias={0: np.random.uniform(-3.0, 3.0)},
    )


def _construct_cached_request_state(req_id_suffix: int):
    prompt_token_ids = [np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(0, MAX_PROMPT_SIZE))]
    output_token_ids = [np.random.randint(0, VOCAB_SIZE) for _ in range(np.random.randint(0, NUM_OUTPUT_TOKENS))]
    return CachedRequestState(
        req_id=f"req_id_{req_id_suffix}",
        prompt_token_ids=prompt_token_ids,
        sampling_params=_create_sampling_params(),
        pooling_params=None,
        mm_features=[],
        block_ids=([], ),
        generator=None,
        # A decoding request has computed every known token except the last one.
        num_computed_tokens=max(0,
                                len(prompt_token_ids) + len(output_token_ids) - 1),
        output_token_ids=output_token_ids,
    )


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("batch_size", [1, 2, 32, 64])
def test_sampling_metadata_in_input_batch(device: str, batch_size: int):
    """
    Tests the logic for managing sampling metadata in the InputBatch.

    This test involves adding a set of requests to the InputBatch,
    followed by removing a subset of them. Afterward, the batch is compacted,
    and the `make_sampling_metadata` method is invoked on the batch. The
    output of `make_sampling_metadata` is then compared against the expected
    results to ensure correctness.

    Note: Ignore logits processor logic, which is tested separately
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    reqs: list[CachedRequestState] = []
    req_id_reqs = {}
    req_id_output_token_ids = {}

    # Add requests
    for req_index in range(batch_size):
        req: CachedRequestState = _construct_cached_request_state(req_index)
        assigned_req_index = input_batch.add_request(req)
        assert req_index == assigned_req_index
        reqs.append(req)
        req_id_reqs[req.req_id] = req
        req_id_output_token_ids[req.req_id] = req.output_token_ids

    # Remove some requests
    req_ids_to_remove, req_indices_to_remove = _remove_requests(input_batch, batch_size, reqs)
    req_ids_retained = set(req_id_reqs.keys()) - req_ids_to_remove

    # Compact the input batch
    input_batch.condense(req_indices_to_remove)
    input_batch.refresh_sampling_metadata()

    # Generate the sampling metadata
    sampling_metadata = input_batch._make_sampling_metadata()

    # Create expected output.
    expected_sampling_metadata = _construct_expected_sampling_metadata(reqs,
                                                                       req_ids_retained,
                                                                       input_batch.req_id_to_index,
                                                                       device=torch.device(device))

    def same(t1: Optional[torch.Tensor], t2: Optional[torch.Tensor]) -> bool:
        return (t1 is None and t2 is None) or (t1 is not None and t2 is not None and torch.allclose(t1, t2))

    # Assert the actual and expected output.
    assert torch.allclose(expected_sampling_metadata.temperature, sampling_metadata.temperature)
    assert same(expected_sampling_metadata.top_p, sampling_metadata.top_p)
    assert same(expected_sampling_metadata.top_k, sampling_metadata.top_k)
    assert torch.allclose(
        expected_sampling_metadata.frequency_penalties,
        sampling_metadata.frequency_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.presence_penalties,
        sampling_metadata.presence_penalties,
    )
    assert torch.allclose(
        expected_sampling_metadata.repetition_penalties,
        sampling_metadata.repetition_penalties,
    )
    assert torch.allclose(expected_sampling_metadata.prompt_token_ids, sampling_metadata.prompt_token_ids)
    assert (expected_sampling_metadata.output_token_ids == sampling_metadata.output_token_ids)
    assert expected_sampling_metadata.no_penalties == \
           sampling_metadata.no_penalties
    if sampling_metadata.allowed_token_ids_mask:
        assert torch.allclose(expected_sampling_metadata.allowed_token_ids_mask,
                              sampling_metadata.allowed_token_ids_mask)
    assert expected_sampling_metadata.bad_words_token_ids == \
        sampling_metadata.bad_words_token_ids


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("skip_copy", [False, True])
def test_selective_sampling_metadata_takes_the_requested_rows(device: str, skip_copy: bool):
    """
    make_selective_sampling_metadata gathers every per-request field in the
    order of the requests it is given, including the repeats the runner pads
    a batch with, whether it copies the fields to the device first or not.
    """
    batch_size = 8
    input_batch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    reqs = [_construct_cached_request_state(i) for i in range(batch_size)]
    for req in reqs:
        input_batch.add_request(req)
    # Copies every field to the device, which skip_copy relies on.
    input_batch.refresh_sampling_metadata()

    picked = [reqs[i] for i in (5, 0, 3)] + [reqs[5]] * 2
    metadata = input_batch.make_selective_sampling_metadata([(r.req_id, r.output_token_ids) for r in picked],
                                                            skip_copy=skip_copy)
    rows = [input_batch.req_id_to_index[r.req_id] for r in picked]

    assert torch.equal(metadata.temperature.cpu(), input_batch.temperature_cpu_tensor[rows])
    if metadata.top_p is not None:
        assert torch.equal(metadata.top_p.cpu(), input_batch.top_p_cpu_tensor[rows])
    if metadata.top_k is not None:
        assert torch.equal(metadata.top_k.cpu(), input_batch.top_k_cpu_tensor[rows])
    assert torch.equal(metadata.frequency_penalties.cpu(), input_batch.frequency_penalties_cpu_tensor[rows])
    assert torch.equal(metadata.presence_penalties.cpu(), input_batch.presence_penalties_cpu_tensor[rows])
    assert torch.equal(metadata.repetition_penalties.cpu(), input_batch.repetition_penalties_cpu_tensor[rows])
    assert metadata.output_token_ids == [r.output_token_ids for r in picked]


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("batch_size", [32])
@pytest.mark.parametrize("swap_list", [((0, 1), )])
def test_swap_states_in_input_batch(device: str, batch_size: int, swap_list: list):
    """
    Tests the logic for managing sampling metadata in the InputBatch.

    This test involves adding a set of requests to the InputBatch,
    followed by removing a subset of them. Afterward, the batch is compacted,
    and the `make_sampling_metadata` method is invoked on the batch. The
    output of `make_sampling_metadata` is then compared against the expected
    results to ensure correctness.

    Note: Ignore logits processor logic, which is tested separately
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    ref_input_batch: InputBatch = InputBatch(
        max_num_reqs=batch_size,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=1024,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )

    reqs: list[CachedRequestState] = []
    req_id_reqs = {}
    req_id_output_token_ids = {}
    # Add requests
    for req_index in range(batch_size):
        req: CachedRequestState = _construct_cached_request_state(req_index)
        assigned_req_index = input_batch.add_request(req)
        assert assigned_req_index == req_index
        reqs.append(req)
        req_id_reqs[req.req_id] = req
        req_id_output_token_ids[req.req_id] = req.output_token_ids

    reordered_reqs = reqs.copy()
    for swap_pair in swap_list:
        reordered_reqs[swap_pair[0]], reordered_reqs[swap_pair[1]] = \
            reordered_reqs[swap_pair[1]], reordered_reqs[swap_pair[0]]
        input_batch.swap_states(swap_pair[0], swap_pair[1])

    for req_index in range(batch_size):
        req = reordered_reqs[req_index]
        assigned_req_index = ref_input_batch.add_request(req)
        assert assigned_req_index == req_index

    input_batch.refresh_sampling_metadata()
    ref_input_batch.refresh_sampling_metadata()

    _compare_objs(input_batch, ref_input_batch)


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_no_token_bleed_across_requests_in_input_batch(device: str):
    """
    Cross-request isolation: two concurrent requests in the same batch must not
    see each other's tokens. Each request's row in ``token_ids_cpu`` must hold
    only its own prompt tokens.
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=2,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )

    prompt_a = [1, 2, 3, 4]
    prompt_b = [10, 20, 30]
    for req_id, prompt in (("req_a", prompt_a), ("req_b", prompt_b)):
        input_batch.add_request(
            CachedRequestState(
                req_id=req_id,
                prompt_token_ids=prompt,
                sampling_params=_create_sampling_params(),
                pooling_params=None,
                mm_features=[],
                block_ids=([], ),
                generator=None,
                num_computed_tokens=0,
                output_token_ids=[],
            ))

    idx_a = input_batch.req_id_to_index["req_a"]
    idx_b = input_batch.req_id_to_index["req_b"]

    row_a = input_batch.token_ids_cpu[idx_a, :len(prompt_a)].tolist()
    row_b = input_batch.token_ids_cpu[idx_b, :len(prompt_b)].tolist()

    assert row_a == prompt_a
    assert row_b == prompt_b
    # No token from one request appears in the other's slot.
    assert not (set(prompt_a) & set(row_b))
    assert not (set(prompt_b) & set(row_a))


@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("num_computed_tokens, expect_folded", [(0, True), (5, True), (11, False)])
def test_resumed_request_num_prompt_tokens(device: str, num_computed_tokens: int, expect_folded: bool):
    """
    A request with prompt=8 and output=4 (N=12) that has a gap before N-1 is
    recomputing after preemption, so its output tokens are folded into the
    prompt. With computed == N-1 it is a running decode and keeps its prompt.
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=1,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    prompt = list(range(8))
    output = [100, 101, 102, 103]
    req_index = input_batch.add_request(
        CachedRequestState(
            req_id="req",
            prompt_token_ids=prompt,
            sampling_params=_create_sampling_params(),
            pooling_params=None,
            mm_features=[],
            block_ids=([], ),
            generator=None,
            num_computed_tokens=num_computed_tokens,
            output_token_ids=output,
        ))

    expected = len(prompt) + len(output) if expect_folded else len(prompt)
    assert input_batch.num_prompt_tokens[req_index] == expected


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_selective_sampling_metadata_rekeys_bad_words(device: str):
    """
    Selective sampling metadata covers only the sampled rows, so the bad
    words map must be keyed by the row in that selection, not by the
    persistent batch index.
    """
    input_batch: InputBatch = InputBatch(
        max_num_reqs=3,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    bad_words = {"req_0": None, "req_1": [[7]], "req_2": [[8, 9]]}
    for req_id, words in bad_words.items():
        sampling_params = SamplingParams()
        sampling_params._bad_words_token_ids = words
        input_batch.add_request(
            CachedRequestState(
                req_id=req_id,
                prompt_token_ids=[1, 2, 3],
                sampling_params=sampling_params,
                pooling_params=None,
                mm_features=[],
                block_ids=([], ),
                generator=None,
                num_computed_tokens=0,
                output_token_ids=[],
            ))
    input_batch.refresh_sampling_metadata()

    # A single request sampled alone, as for a prefill.
    metadata = input_batch.make_selective_sampling_metadata([("req_2", [])])
    assert metadata.bad_words_token_ids == {0: [[8, 9]]}

    # Several requests in an order that differs from the batch order.
    metadata = input_batch.make_selective_sampling_metadata([("req_2", []), ("req_0", []), ("req_1", [])])
    assert metadata.bad_words_token_ids == {0: [[8, 9]], 2: [[7]]}

    # Padded selection: duplicates of the first request must not get entries.
    metadata = input_batch.make_selective_sampling_metadata([("req_2", []), ("req_1", []), ("req_2", []),
                                                             ("req_2", [])])
    assert metadata.bad_words_token_ids == {0: [[8, 9]], 1: [[7]]}


def _seeded_batch(device: str, seeds: dict[str, Optional[int]]) -> InputBatch:
    """A batch of random-sampling requests; the ones with a seed get their own generator, as the runner gives them."""
    input_batch = InputBatch(
        max_num_reqs=len(seeds),
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=device != "cpu" and is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
    )
    for req_id, seed in seeds.items():
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)
        input_batch.add_request(
            CachedRequestState(
                req_id=req_id,
                prompt_token_ids=[1, 2, 3],
                sampling_params=SamplingParams(temperature=1.0, seed=seed),
                pooling_params=None,
                mm_features=[],
                block_ids=([], ),
                generator=generator,
                num_computed_tokens=0,
                output_token_ids=[],
            ))
    input_batch.refresh_sampling_metadata()
    return input_batch


def _draws_after(device: str, seed: int, num_draws: int) -> torch.Tensor:
    """What a generator with this seed draws next after num_draws one-row sampling calls."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    probs = torch.full((1, VOCAB_SIZE), 1.0 / VOCAB_SIZE, device=device)
    for _ in range(num_draws):
        random_sample(probs.clone(), {0: generator})
    return torch.rand(8, generator=generator, device=device).cpu()


@pytest.mark.parametrize("device", SAMPLING_DEVICES)
def test_selective_sampling_metadata_discarded_row_keeps_its_generator(device: str):
    """Async scheduling samples a prefill chunk that does not finish its prompt and throws the token away. That row
    must not draw from the request's generator, or a seeded request's stream depends on how its prompt was
    chunked."""
    input_batch = _seeded_batch(device, {"req_0": 7, "req_1": None, "req_2": 8})
    req_ids = ["req_0", "req_1", "req_2"]
    # skip_copy: the generators do not depend on it, and it keeps the CPU variant off the host-to-HPU update.
    metadata = input_batch.make_selective_sampling_metadata([(r, []) for r in req_ids],
                                                            skip_copy=True,
                                                            discarded_rows={input_batch.req_id_to_index["req_2"]})
    assert metadata.generators.keys() == {0}

    random_sample(torch.full((3, VOCAB_SIZE), 1.0 / VOCAB_SIZE, device=device), metadata.generators)
    generators = {r: input_batch.generators[input_batch.req_id_to_index[r]] for r in ("req_0", "req_2")}
    assert torch.equal(torch.rand(8, generator=generators["req_0"], device=device).cpu(), _draws_after(device, 7, 1))
    assert torch.equal(torch.rand(8, generator=generators["req_2"], device=device).cpu(), _draws_after(device, 8, 0))


@pytest.mark.parametrize("device", SAMPLING_DEVICES)
def test_selective_sampling_metadata_padded_rows_keep_one_generator(device: str):
    """A padded sampling call repeats its first request. Only that request's own row may draw from its generator:
    one sample per step, whatever the bucket size."""
    input_batch = _seeded_batch(device, {"req_0": 7, "req_1": None})
    metadata = input_batch.make_selective_sampling_metadata([("req_0", []), ("req_1", []), ("req_0", []),
                                                             ("req_0", [])],
                                                            skip_copy=True)
    assert metadata.generators.keys() == {0}

    random_sample(torch.full((4, VOCAB_SIZE), 1.0 / VOCAB_SIZE, device=device), metadata.generators)
    generator = input_batch.generators[input_batch.req_id_to_index["req_0"]]
    assert torch.equal(torch.rand(8, generator=generator, device=device).cpu(), _draws_after(device, 7, 1))


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_selective_sampling_metadata_after_swap(device: str):
    """
    swap_states on a step where no request joined or left (skip_copy=True)
    must not leave a moved row with the previous owner's sampling params on
    the device, or with the previous owner's prompt token ids.
    """
    params = [
        SamplingParams(temperature=0.0, top_p=1.0, top_k=0, presence_penalty=0.0),
        SamplingParams(temperature=0.9, top_p=0.5, top_k=5, presence_penalty=1.5, repetition_penalty=1.2),
        SamplingParams(temperature=0.3, top_p=0.8, top_k=2, frequency_penalty=0.7),
    ]
    prompts = [[1, 2, 3], [10, 20, 30, 40, 50], [7, 8]]
    outputs = [[4], [60, 61], [9, 9, 9]]

    def make_batch() -> InputBatch:
        return InputBatch(
            max_num_reqs=len(params),
            max_model_len=1024,
            max_num_batched_tokens=1024,
            device=torch.device(device),
            pin_memory=is_pin_memory_available(),
            vocab_size=VOCAB_SIZE,
            block_sizes=[1],
            kernel_block_sizes=[1],
        )

    def make_req(i: int) -> CachedRequestState:
        return CachedRequestState(
            req_id=f"req_{i}",
            prompt_token_ids=prompts[i],
            sampling_params=params[i],
            pooling_params=None,
            mm_features=[],
            block_ids=([], ),
            generator=None,
            num_computed_tokens=len(prompts[i]) + len(outputs[i]) - 1,
            output_token_ids=list(outputs[i]),
        )

    def selective(batch: InputBatch, order: list[int], skip_copy: bool) -> SamplingMetadata:
        return batch.make_selective_sampling_metadata([(f"req_{i}", outputs[i]) for i in order], skip_copy=skip_copy)

    # Step 1: all requests join, the device rows are copied.
    batch = make_batch()
    for i in range(len(params)):
        batch.add_request(make_req(i))
    batch.refresh_sampling_metadata()
    selective(batch, [0, 1, 2], skip_copy=False)
    # Steady decode step: fills the prompt token ids cache in the old row order.
    selective(batch, [0, 1, 2], skip_copy=True)

    # Step 2: nobody joins or leaves, but the batch reorders its rows.
    batch.swap_states(0, 1)
    order = [1, 0, 2]
    got = selective(batch, order, skip_copy=True)

    # Reference: the same requests added directly in the swapped order.
    ref_batch = make_batch()
    for i in order:
        ref_batch.add_request(make_req(i))
    ref_batch.refresh_sampling_metadata()
    want = selective(ref_batch, order, skip_copy=False)

    for name in ("temperature", "top_p", "top_k", "frequency_penalties", "presence_penalties", "repetition_penalties",
                 "prompt_token_ids"):
        a, b = getattr(got, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert torch.equal(a.cpu(), b.cpu()), f"{name}: {a.cpu().tolist()} != {b.cpu().tolist()}"


# ---------------------------------------------------------------------------
# make_selective_sampling_metadata: trivial-selection fast paths
# ---------------------------------------------------------------------------
#
# `make_selective_sampling_metadata` takes two fast paths for trivial
# selections -- the identity prefix (req_indices == [0..n)) and the
# all-equal broadcast (the decode `pad_to` shape, where a single request's
# row index is repeated to the logits bucket size) -- and updates/reads the
# sampling-param buffers with plain slices instead of the eager index-op
# family (torch.tensor(idx) + index_copy_ updates and tensor[req_indices]
# gathers). The battery below pins the fast-path results byte-equal to the
# index-gather semantics they replace.
#
# The broadcast branch (the 0-d `copy_` update and the `.repeat` read in
# `make_selective_sampling_metadata`) is never reached by sampler warmup:
# `warmup_sampler` maps the dummy requests to indices 0..n-1 with
# pad_to == batch_size, so it only ever takes the identity branch. The
# broadcast rows below are the explicit coverage for it.

_HAS_HPU = hasattr(torch, "hpu") and torch.hpu.is_available()
# On Gaudi hardware (the `hpu_unit_tests` CI job) this is ['hpu'] and
# `async_h2d_update` is the real helper. On a host without a device the
# battery falls back to CPU with a CPU-faithful stand-in for
# `async_h2d_update` (the real helper hardcodes device="hpu"); the stand-in
# mirrors vllm_gaudi.utils.async_h2d_update and is applied identically to
# every code path under test, so equivalence assertions stay exact.
SELECTIVE_DEVICES = ["hpu"] if _HAS_HPU else ["cpu"]


def _cpu_faithful_async_h2d_update(source, dest, indices, device="cpu", indices_device=None):
    # Mirrors vllm_gaudi.utils.async_h2d_update after #1911: an optional
    # pre-copied device index is accepted and reused.
    idx = indices_device if indices_device is not None else torch.tensor(indices, dtype=torch.long, device=dest.device)
    vals = source[indices].to(dest.device, non_blocking=True)
    dest.index_copy_(0, idx, vals)


def _patch_h2d_update_for_cpu(monkeypatch, device: str):
    if device != "cpu":
        return
    monkeypatch.setattr(hib_module, "async_h2d_update", _cpu_faithful_async_h2d_update)


def _make_selective_batch(device: str, n_reqs: int, penalties: bool = False) -> InputBatch:
    input_batch = InputBatch(
        max_num_reqs=64,
        max_model_len=128,
        max_num_batched_tokens=64,
        device=torch.device(device),
        pin_memory=False,
        vocab_size=1000,
        block_sizes=[128],
        kernel_block_sizes=[128],
    )
    for i in range(n_reqs):
        sampling_params = SamplingParams(temperature=0.5 + 0.01 * i, top_p=0.9 - 0.01 * i, top_k=17 + i)
        if penalties:
            sampling_params.frequency_penalty = 0.5 + 0.01 * i
            sampling_params.presence_penalty = 0.25 + 0.01 * i
            sampling_params.repetition_penalty = 1.0 + 0.05 * (i + 1)
        input_batch.add_request(
            CachedRequestState(
                req_id=f"r{i}",
                prompt_token_ids=list(range(i, i + 32)),
                mm_features=[],
                sampling_params=sampling_params,
                pooling_params=None,
                generator=None,
                block_ids=([[i]]),
                num_computed_tokens=32,
                output_token_ids=[],
            ))
    return input_batch


def _selection(req_indices: list[int]) -> list[tuple[str, list[int]]]:
    # The same selection read by the identity check: request "r{i}" lives at
    # input-batch row i in the batch built by _make_selective_batch.
    return [(f"r{i}", []) for i in req_indices]


def _expected_gather(input_batch: InputBatch, req_indices: list[int], device: torch.device):
    """Reference semantics: the index-gather the fast paths replace, read
    off the host-side CPU tensors so the expected values are independent of
    which update branch ran."""
    temperature = input_batch.temperature_cpu_tensor[req_indices].to(device)
    top_p = (None if input_batch.no_top_p else input_batch.top_p_cpu_tensor[req_indices].to(device))
    top_k = (None if input_batch.no_top_k else input_batch.top_k_cpu_tensor[req_indices].to(device))
    return temperature, top_p, top_k


def _same(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
@pytest.mark.parametrize("num_selected", [1, 2, 3, 4, 5, 6, 7, 8])
def test_selective_sampling_metadata_identity_equivalence(device: str, num_selected: int, monkeypatch):
    """Identity-prefix fast path (req_indices == [0..n)).

    Result fields are byte-equal to the index-gather semantics and the
    device buffers hold the host values for the selected rows. This is the
    shape warmup also exercises (pad_to == batch_size), plus the unpadded
    multi-request selection.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=8)
    req_indices = list(range(num_selected))

    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices))

    exp_t, exp_p, exp_k = _expected_gather(input_batch, req_indices, metadata.temperature.device)
    assert _same(metadata.temperature, exp_t)
    assert _same(metadata.top_p, exp_p)
    assert _same(metadata.top_k, exp_k)
    assert torch.equal(input_batch.temperature[req_indices],
                       input_batch.temperature_cpu_tensor[req_indices].to(metadata.temperature.device))


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
@pytest.mark.parametrize("num_selected", [1, 2, 3, 8])
def test_selective_sampling_metadata_skip_copy_equivalence(device: str, num_selected: int, monkeypatch):
    """skip_copy=True (parameters already on device from a prior pass).

    After an identity call with skip_copy=False populates the rows, a
    skip_copy call over the same selection must return byte-equal fields
    without re-updating.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=8)
    req_indices = list(range(num_selected))

    input_batch.make_selective_sampling_metadata(_selection(req_indices))
    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices), skip_copy=True)

    exp_t, exp_p, exp_k = _expected_gather(input_batch, req_indices, metadata.temperature.device)
    assert _same(metadata.temperature, exp_t)
    assert _same(metadata.top_p, exp_p)
    assert _same(metadata.top_k, exp_k)


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
@pytest.mark.parametrize("num_selected", [1, 2, 4, 17])
@pytest.mark.parametrize("row", [0, 2, 5])
def test_selective_sampling_metadata_broadcast_equivalence(device: str, num_selected: int, row: int, monkeypatch):
    """Broadcast fast path: all-equal indices (decode `pad_to` shape).

    Exercises both halves of the branch that sampler warmup never reaches:
    the 0-d `copy_` row update and the `.repeat` read. The result must be
    byte-equal to selecting the same row n times via the index path.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=8)
    req_indices = [row] * num_selected

    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices))

    dev = metadata.temperature.device
    exp_t, exp_p, exp_k = _expected_gather(input_batch, req_indices, dev)
    assert _same(metadata.temperature, exp_t)
    assert _same(metadata.top_p, exp_p)
    assert _same(metadata.top_k, exp_k)
    # The repeat must actually be n rows of the single selected row.
    assert metadata.temperature.shape == (num_selected, )
    assert torch.equal(metadata.temperature, metadata.temperature[0:1].expand(num_selected).contiguous())


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
@pytest.mark.parametrize("req_indices", [[3, 1, 0, 2], [0, 0, 1, 1, 2], [7, 5, 3]])
def test_selective_sampling_metadata_nonidentity_unchanged(device: str, req_indices: list[int], monkeypatch):
    """Non-trivial selections (permutation / mixed repeat / subset).

    These must keep taking the untouched index-op path; results are
    byte-equal to the reference gather.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=8)

    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices))

    exp_t, exp_p, exp_k = _expected_gather(input_batch, req_indices, metadata.temperature.device)
    assert _same(metadata.temperature, exp_t)
    assert _same(metadata.top_p, exp_p)
    assert _same(metadata.top_k, exp_k)


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
def test_selective_sampling_metadata_no_penalties_fields_none(device: str, monkeypatch):
    """Regression guard: with no request carrying penalties, the three
    penalty fields must be None instead of gathers of host-stale device
    memory. Pre-fix code gathered them unconditionally; this row fails on
    that behavior and pins the None-if-unset convention already used for
    top_p/top_k in the same constructor.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=4, penalties=False)

    metadata = input_batch.make_selective_sampling_metadata(_selection([0, 1, 2, 3]))

    assert input_batch.no_penalties
    assert metadata.frequency_penalties is None
    assert metadata.presence_penalties is None
    assert metadata.repetition_penalties is None


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
def test_selective_sampling_metadata_penalties_active_values(device: str, monkeypatch):
    """Penalties-active regression: when any request sets a penalty the
    fields stay byte-equal to the index-gather of the live buffers.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=4, penalties=True)
    req_indices = [0, 1, 2, 3]

    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices))

    assert not input_batch.no_penalties
    dev = metadata.frequency_penalties.device
    assert torch.equal(metadata.frequency_penalties, input_batch.frequency_penalties_cpu_tensor[req_indices].to(dev))
    assert torch.equal(metadata.presence_penalties, input_batch.presence_penalties_cpu_tensor[req_indices].to(dev))
    assert torch.equal(metadata.repetition_penalties, input_batch.repetition_penalties_cpu_tensor[req_indices].to(dev))


@pytest.mark.parametrize("device", SELECTIVE_DEVICES)
def test_selective_sampling_metadata_skip_copy_with_penalties(device: str, monkeypatch):
    """skip_copy + penalties: prompt_token_ids must still be produced from
    the cached host tensor even though the row updates are skipped, and
    penalty fields must stay byte-equal to the live buffers.
    """
    _patch_h2d_update_for_cpu(monkeypatch, device)
    input_batch = _make_selective_batch(device, n_reqs=4, penalties=True)
    req_indices = [0, 1, 2]

    input_batch.make_selective_sampling_metadata(_selection(req_indices))
    metadata = input_batch.make_selective_sampling_metadata(_selection(req_indices), skip_copy=True)

    assert metadata.prompt_token_ids is not None
    assert tuple(metadata.prompt_token_ids.shape[0:1]) == (len(req_indices), )
    dev = metadata.temperature.device
    assert torch.equal(metadata.prompt_token_ids, input_batch._make_prompt_token_ids_cpu_tensor()[req_indices].to(dev))
    assert torch.equal(metadata.frequency_penalties, input_batch.frequency_penalties_cpu_tensor[req_indices].to(dev))


# ---------------------------------------------------------------------------
# Chunked-prefill sample gate predicates (HPUModelRunner helpers)
# ---------------------------------------------------------------------------
#
# The gate skips the per-chunk sampling chain for async-scheduling
# chunked-prefill chunks whose every sampled row stock itself discards
# (row marked invalid in input preparation). These rows pin the predicate
# truth table; they bind the unbound runner methods to a duck-typed
# instance, so they need no model, no scheduler and no device.


class _GateFakeInputBatch:

    def __init__(self):
        # r-logp stands for a request whose sampling_params.logprobs is
        # set: its row is invalid (so the invalid-row check alone would
        # skip the part) but stock would have produced a real
        # logprobs_tensors for it, so the part must take the stock path.
        self.req_id_to_index = {"r-walk": 0, "r-done": 1, "r-mix": 2, "r-logp": 3}
        self.num_logprobs = {"r-logp": 1}
        self.refresh_calls = 0

    def refresh_sampling_metadata(self):
        self.refresh_calls += 1


class _GateFakeRunner:
    _prefill_chunk_gate_active = HPUModelRunner._prefill_chunk_gate_active
    _prefill_part_all_discarded = HPUModelRunner._prefill_part_all_discarded
    _prefill_gate_placeholder = HPUModelRunner._prefill_gate_placeholder

    def __init__(self, async_mode: bool = True):
        self.use_async_scheduling = async_mode
        self.use_structured_output = False
        self.device = torch.device("cpu")
        self.input_batch = _GateFakeInputBatch()
        # Stock marks the forced partial-chunk rows of "r-walk" and
        # "r-logp" invalid.
        self.invalid_req_indices = [0, 3]


GATE_ENV = "VLLM_GAUDI_PREFILL_CHUNK_GATE"


@pytest.mark.parametrize("env_value,expected", [("1", True), ("0", False), (None, True)])
def test_prefill_chunk_gate_env_switch(monkeypatch, env_value: str, expected: bool):
    """The gate is env-switchable for staged rollout (default on; =0
    restores stock behavior exactly); async-scheduling is a precondition by
    construction (invalid_req_indices is only populated on that path)."""
    runner = _GateFakeRunner()
    if env_value is not None:
        monkeypatch.setenv(GATE_ENV, env_value)
    else:
        monkeypatch.delenv(GATE_ENV, raising=False)
    assert runner._prefill_chunk_gate_active() is expected


def test_prefill_chunk_gate_requires_async_scheduling(monkeypatch):
    """With async scheduling off the gate is inactive regardless of env."""
    monkeypatch.setenv(GATE_ENV, "1")
    runner = _GateFakeRunner(async_mode=False)
    assert runner._prefill_chunk_gate_active() is False


@pytest.mark.parametrize(
    "req_id,logits_requests,expected,case",
    [
        # Every sampled row invalid -> stock would discard it all -> skip.
        (["r-walk"], ["r-walk"], True, "all-invalid walk chunk"),
        # A completion row is real -> never skip.
        (["r-done"], ["r-done"], False, "completion chunk"),
        # Merged completing + partial pair keeps the real row -> sample stock.
        (["r-walk", "r-done"], ["r-walk", "r-done"], False, "mixed pair"),
        # Unknown request id (defensive) -> fall back to the stock path.
        (["r-ghost"], ["r-ghost"], False, "unknown request"),
        # No rows at all -> not the gate's case (numel gate upstream).
        ([], [], False, "empty batch part"),
        # Degenerate shape: logits_requests longer than the batch rows.
        (["r-walk"], ["r-walk", "r-extra"], False, "logits_requests longer than rows"),
        # Invalid row that asked for sampled-token logprobs: skipping would
        # silently drop its requested logprobs -> stock path.
        (["r-logp"], ["r-logp"], False, "sampled-token logprobs requested"),
    ])
def test_batch_all_discarded_truth_table(req_id, logits_requests, expected, case, monkeypatch):
    """`_prefill_part_all_discarded` returns True only when stock's own
    invalid_req_indices decision marks every sampled row of this batch
    part invalid (case: {case})."""
    assert case
    runner = _GateFakeRunner()
    assert runner._prefill_part_all_discarded(req_id, logits_requests) is expected


def test_gate_predicate_composition(monkeypatch):
    """Structured output keeps the stock sampling path unconditionally:
    the callsite predicate conjoins not-use-structured-output with the
    gate activation and the all-discarded check."""
    monkeypatch.setenv(GATE_ENV, "1")
    runner = _GateFakeRunner()
    skip = ((not runner.use_structured_output) and runner._prefill_chunk_gate_active()
            and runner._prefill_part_all_discarded(["r-walk"], ["r-walk"]))
    assert skip is True
    runner.use_structured_output = True
    skip = ((not runner.use_structured_output) and runner._prefill_chunk_gate_active()
            and runner._prefill_part_all_discarded(["r-walk"], ["r-walk"]))
    assert skip is False


# ---------------------------------------------------------------------------
# Chunked-prefill gate: [invalid part, valid part] output assembly
# ---------------------------------------------------------------------------
#
# Under async scheduling the step's `sampled_token_ids` is the POSITIONAL
# concat of the per-part sampled rows, while every downstream consumer
# indexes it by INPUT-BATCH ROW: get_output() clears row i for each i in
# invalid_req_indices, prev_req_id_to_index maps each surviving request to
# its input-batch row, and the next step splices/scatters sampled tokens
# through that map (update_async_output_token_ids, input-id scatter). A
# gated part that simply DROPS its rows shifts every later part's rows by
# its row count, so the consumers clear or read the wrong request's
# token. These rows pin the reviewer's [invalid part, valid part] layout:
# fresh request A admitted into a freed low row on a non-completing chunk
# (part 0, invalid -> gate) + request B completing its final chunk in the
# same step as a separate part (part 1, valid -> stock sampler).


def _assemble_prefill_parts(runner, parts):
    """Mirror the prefill sampling loop of HPUModelRunner.sample_tokens for
    device-free constructed batch parts.

    Each part is (req_id, logits_requests, sampled_rows): `sampled_rows`
    is what the stock sampler would contribute (list of token ids, one
    per logits row). The gate decision, the placeholder tensor and the
    predicate are the REAL runner helpers; only the branch glue around
    them (append/extend) is mirrored here because the callsite sits deep
    inside sample_tokens. Returns the assembled async tensor exactly as
    the torch.cat(decode + prefill parts).view(-1, 1) at the callsite.
    """
    prefill_sampled_token_ids = []
    for req_id, logits_requests, sampled_rows in parts:
        # One forced partial logit row per request in the part (async
        # partial-chunk forcing, see _extract_prefill_batch_contents).
        logits_device = torch.zeros(len(logits_requests), 1, dtype=torch.float32)
        if (not runner.use_structured_output and runner._prefill_chunk_gate_active()
                and runner._prefill_part_all_discarded(req_id, logits_requests)):
            prefill_sampled_token_ids.append(runner._prefill_gate_placeholder(logits_device, logits_requests))
        else:
            # Stock: sampler output is int32 (Sampler casts before
            # unsqueeze) and the callsite stores .flatten().
            prefill_sampled_token_ids.append(torch.tensor(sampled_rows, dtype=torch.int32))
    if prefill_sampled_token_ids:
        return torch.cat(prefill_sampled_token_ids).view(-1, 1)
    return torch.empty((0, 1), dtype=torch.int32)


def _get_output_clear(assembled, invalid_req_indices):
    """Replicates AsyncHPUModelRunnerOutput.get_output()'s clear contract
    (the wrapper itself needs an HPU copy stream, unavailable deviceless):
    tolist the assembled tensor and clear the entry at every invalid ROW.
    Returns the per-row list of surviving token ids."""
    valid_sampled_token_ids = assembled.tolist()
    for i in invalid_req_indices:
        if i < len(valid_sampled_token_ids):
            valid_sampled_token_ids[i].clear()
    return valid_sampled_token_ids


def _reviewer_layout_runner():
    """A at row 0: fresh chunked-prefill part, non-completing chunk ->
    stock marks its row INVALID. B at row 1: final chunk -> valid. Two
    separate parts (merge refused for a history-carrying part), exactly
    the layout from the review."""
    runner = _GateFakeRunner()
    runner.input_batch.req_id_to_index = {"A": 0, "B": 1}
    runner.input_batch.num_logprobs = {}
    runner.invalid_req_indices = [0]
    return runner


def test_chunk_gate_invalid_then_valid_part_row_alignment(monkeypatch):
    """The [invalid part, valid part] pin: with the gate skipping part 0,
    the assembly must still have one row per input-batch row so that
    get_output's row-indexed clear leaves B's token at row 1."""
    monkeypatch.setenv(GATE_ENV, "1")
    runner = _reviewer_layout_runner()
    t_b = 777
    assembled = _assemble_prefill_parts(
        runner,
        [
            (["A"], ["A"], [-1]),  # gate-skipped partial-chunk part (invalid row 0)
            (["B"], ["B"], [t_b])
        ],  # completion part via stock sampler (row 1)
    )
    # a. one row per input-batch row (2), not 1: the dropped-row class
    # shifts every later row and is the defect being pinned.
    assert assembled.shape[0] == 2
    # d. placeholder rows are sentinel-valued and dtype-match the stock
    # int32 flatten so a drift breaks loudly here.
    assert assembled.dtype == torch.int32
    assert assembled[0].item() == -1
    # b. get_output clears ONLY position 0 (row of the invalid request).
    surviving = _get_output_clear(assembled, runner.invalid_req_indices)
    assert surviving[0] == []
    assert surviving[1] == [t_b]
    # c. prev_req_id_to_index (built excluding invalid rows, same rule as
    # the runner) must find B's token at its own row.
    prev_req_id_to_index = {"B": 1}  # A excluded: row 0 is invalid
    assert surviving[prev_req_id_to_index["B"]] == [t_b]

    # Reproduction of the pinned defect: assembling the same step the way
    # the gate did BEFORE the placeholder-row fix (skip = contribute no
    # rows) yields a size-1 tensor whose row-indexed consumers hit B's
    # token with A's clear — the exact reviewer layout.
    defective = torch.cat([torch.tensor([t_b], dtype=torch.int32)]).view(-1, 1)
    defective_surviving = _get_output_clear(defective, runner.invalid_req_indices)
    assert defective.shape[0] == 1  # row 1 no longer exists
    # get_output's row-0 clear consumed B's only row:
    assert defective_surviving[0] == []
    # ...and the next-step splice would index past the end:
    with pytest.raises(IndexError):
        _ = defective_surviving[prev_req_id_to_index["B"]]


def test_chunk_gate_gate_off_assembly_matches_stock_positions(monkeypatch):
    """Equivalence row: with the gate disabled (env 0) the same layout
    takes the stock path for both parts; row positions must be identical
    to the gated assembly (stock always contributes one row per prefill
    request, so position == row on both arms)."""
    monkeypatch.setenv(GATE_ENV, "0")
    runner = _reviewer_layout_runner()
    t_b = 777
    stock_assembled = _assemble_prefill_parts(
        runner,
        [(["A"], ["A"], [42]), (["B"], ["B"], [t_b])],
    )
    monkeypatch.setenv(GATE_ENV, "1")
    gated_assembled = _assemble_prefill_parts(
        runner,
        [(["A"], ["A"], [42]), (["B"], ["B"], [t_b])],
    )
    assert stock_assembled.shape == gated_assembled.shape == (2, 1)
    stock_surviving = _get_output_clear(stock_assembled, runner.invalid_req_indices)
    gated_surviving = _get_output_clear(gated_assembled, runner.invalid_req_indices)
    # B's token survives at the same row index on both arms.
    assert stock_surviving[1] == gated_surviving[1] == [t_b]
    assert stock_surviving[0] == gated_surviving[0] == []


def test_chunk_gate_more_rows_than_requests_placeholder_count(monkeypatch):
    """A part whose logits carry more rows than requests (multi-logit
    degenerate shape) still contributes one placeholder per sampler row
    when logits_requests is None; with logits_requests set the count
    follows it, mirroring the sampled-row count the stock path extends."""
    monkeypatch.setenv(GATE_ENV, "1")
    runner = _reviewer_layout_runner()
    logits_device = torch.zeros(3, 1, dtype=torch.float32)
    ph = runner._prefill_gate_placeholder(logits_device, None)
    assert ph.shape == (3, )
    ph2 = runner._prefill_gate_placeholder(logits_device, ["A"])
    assert ph2.shape == (1, )
    assert ph.dtype == torch.int32 and ph2.dtype == torch.int32
    assert bool((ph == -1).all()) and bool((ph2 == -1).all())

def _reasoning_batch(device: str, max_num_reqs: int) -> InputBatch:
    reasoning_config = MagicMock(spec=ReasoningConfig,
                                 enabled=True,
                                 reasoning_start_token_ids=[THINK_START],
                                 reasoning_end_token_ids=[THINK_END])
    return InputBatch(
        max_num_reqs=max_num_reqs,
        max_model_len=1024,
        max_num_batched_tokens=1024,
        device=torch.device(device),
        pin_memory=is_pin_memory_available(),
        vocab_size=VOCAB_SIZE,
        block_sizes=[1],
        kernel_block_sizes=[1],
        reasoning_config=reasoning_config,
    )


def _thinking_req(req_id: str, budget: Optional[int]) -> CachedRequestState:
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(thinking_token_budget=budget),
        pooling_params=None,
        mm_features=[],
        block_ids=([], ),
        generator=None,
        num_computed_tokens=4,
        output_token_ids=[THINK_START, 5, 6],
    )


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_thinking_budget_state_leaves_with_its_request(device: str):
    """condense moves a row without a budget into the row of a budgeted request that left while thinking.

    The moved request must not inherit the budget state that was in that row. A reorder swap follows in the same
    step, as in the runner, and must carry the other budgeted request's state along.
    """
    batch = _reasoning_batch(device, 4)
    for req_id, budget in (("req_0", None), ("req_1", 2), ("req_2", 7), ("req_3", None)):
        batch.add_request(_thinking_req(req_id, budget))
    batch.update_logitsprocs()
    holder = batch.thinking_budget_state_holder
    assert holder is not None and set(holder._state) == {1, 2}
    req_2_state = holder._state[2]

    batch.remove_request("req_1")
    batch.condense([1])
    batch.swap_states(0, 2)
    batch.update_logitsprocs()
    assert batch.req_id_to_index == {"req_2": 0, "req_3": 1, "req_0": 2}
    assert holder._state == {0: req_2_state}, f"budget state in rows {set(holder._state)}"
    metadata = batch.make_selective_sampling_metadata([("req_3", [THINK_START, 5, 6])])
    assert metadata.thinking_budget_state_holder is None


@pytest.mark.parametrize("device", CUDA_DEVICES)
def test_thinking_budget_view_rekeys_rows_of_the_call(device: str):
    """A sampling call's view of the holder is keyed by call row, skips padding rows, and shares the state."""
    batch = _reasoning_batch(device, 3)
    for req_id, budget in (("req_0", None), ("req_1", 4), ("req_2", 2)):
        batch.add_request(_thinking_req(req_id, budget))
    batch.update_logitsprocs()
    holder = batch.thinking_budget_state_holder
    assert holder is not None

    # A call without a budgeted row gets no holder.
    assert batch.make_selective_sampling_metadata([("req_0", [])]).thinking_budget_state_holder is None
    # Padded call, in another order than the batch: req_2 is call row 0, its copies are padding.
    outputs = {req_id: list(batch.req_output_token_ids[i]) for req_id, i in batch.req_id_to_index.items()}
    order = ["req_2", "req_0", "req_1", "req_2", "req_2"]
    metadata = batch.make_selective_sampling_metadata([(req_id, outputs[req_id]) for req_id in order])
    view = metadata.thinking_budget_state_holder
    assert view is not None and view is not holder
    assert view._state == {0: holder._state[2], 2: holder._state[1]}
    assert view._state[0] is holder._state[2]
    # Budgeted rows get their outputs; the row without a budget or penalties does not.
    assert metadata.output_token_ids == [outputs["req_2"], [], outputs["req_1"], outputs["req_2"], outputs["req_2"]]

