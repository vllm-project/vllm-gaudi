# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ngram drafter serves batches with more rows than max_num_seqs.

The warmup rebuilds the input batch with as many rows as the largest decode bucket, which linear bucketing lets
exceed max_num_seqs, and that batch keeps serving. The drafter's result buffers have max_num_seqs rows, and its numba
kernel writes past them without a bounds check before Python indexing fails.
"""

from types import SimpleNamespace

import numpy as np

from vllm_gaudi.v1._vendored.spec_decode.ngram_proposer import NgramProposer
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

MAX_MODEL_LEN = 64


def _ngram_runner(max_num_seqs: int, num_rows: int) -> SimpleNamespace:
    speculative_config = SimpleNamespace(prompt_lookup_min=2, prompt_lookup_max=3, num_speculative_tokens=2)
    drafter = NgramProposer(
        SimpleNamespace(speculative_config=speculative_config,
                        model_config=SimpleNamespace(max_model_len=MAX_MODEL_LEN),
                        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
                        parallel_config=SimpleNamespace(tensor_parallel_size=1)))
    token_ids_cpu = np.zeros((num_rows, MAX_MODEL_LEN), dtype=np.int32)
    token_ids_cpu[:, :8] = [1, 2, 3, 1, 2, 3, 1, 2]
    input_batch = SimpleNamespace(num_tokens_no_spec=np.full(num_rows, 8, dtype=np.int32), token_ids_cpu=token_ids_cpu)
    return SimpleNamespace(speculative_config=speculative_config, drafter=drafter, input_batch=input_batch)


def test_ngram_drafts_for_more_rows_than_max_num_seqs():
    runner = _ngram_runner(max_num_seqs=2, num_rows=4)
    drafts = HPUModelRunner.propose_ngram_draft_token_ids(runner, [[2]] * 4)
    # "3 1 2" ends the context and was followed by "3 1".
    assert drafts == [[3, 1]] * 4


def test_ngram_rows_without_a_sample_get_a_placeholder():
    runner = _ngram_runner(max_num_seqs=2, num_rows=4)
    drafts = HPUModelRunner.propose_ngram_draft_token_ids(runner, [[2], [], [2], []])
    assert drafts == [[3, 1], [-1], [3, 1], [-1]]
