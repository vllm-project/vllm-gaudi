# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the draft counts HPUModelRunner reports for the spec-decode metrics.

The scheduler counts num_drafted_tokens_per_req / num_verified_tokens_per_req of the output rows. Without them it
counts every scheduled slot, -1 placeholders included, so an ngram step without a match counted one draft.
"""

from vllm_gaudi.v1._vendored.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

counts = HPUModelRunner._spec_decode_draft_counts


def test_step_without_drafts_reports_nothing():
    assert counts({}, ["a", "b"], 2, {}) is None


def test_placeholders_are_not_drafts():
    # Decodes a, b, c (b had no ngram match), then a prefill d whose drafts came with a recompute and are not
    # verified, and a prefill e without drafts.
    scheduled = {"a": [5, PLACEHOLDER_TOKEN_ID], "b": [PLACEHOLDER_TOKEN_ID], "c": [7, 8], "d": [9]}
    assert counts(scheduled, ["a", "b", "c", "d", "e"], 3, {}) == [1, 0, 2, 0, 0]


def test_rows_follow_the_batch_order():
    scheduled = {"a": [5, 6], "b": [7]}
    assert counts(scheduled, ["b", "a"], 2, {}) == [1, 2]


def test_async_rows_with_device_drafts_count_every_slot():
    # Under async speculative decoding the host holds -1 placeholders. a ran in the previous step and verifies
    # that step's device drafts; b was re-added after a skipped step and verifies the placeholder.
    scheduled = {"a": [PLACEHOLDER_TOKEN_ID], "b": [PLACEHOLDER_TOKEN_ID]}
    assert counts(scheduled, ["a", "b"], 2, {"a": 0}) == [1, 0]
