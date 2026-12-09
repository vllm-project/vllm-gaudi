# SPDX-License-Identifier: Apache-2.0
###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""Multimodal warmup must skip every modality whose per-prompt limit is 0.

A limit of 0 disables the modality, so the processor builds no dummy item for it. Warming it anyway made engine start
fail with "KeyError: Modality 'video' not found" for limit_mm_per_prompt={"image": 1, "video": 0}, and the same for
Kimi's 'vision_chunk' when the 'image' entry it falls back to has a count of 0.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


class _Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.vision_bucket_manager = SimpleNamespace(is_batch_based=False, multimodal_resolutions=[(448, 448, None)])

    def embed_multimodal(self, **kwargs):
        return []


def _warmed_modalities(limit_per_prompt: dict, mm_limits: dict[str, int]) -> list[str]:
    """Run the real warmup_multimodal_graphs and return the modalities it built a dummy batch for."""
    warmed: list[str] = []

    def record_dummy_batch(modality, **kwargs):
        warmed.append(modality)
        return {}

    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.model = _Model()
    runner.supports_mm_inputs = True
    runner.vllm_config = MagicMock()
    runner.mm_registry = MagicMock()
    runner.model_config = SimpleNamespace(
        get_multimodal_config=lambda: SimpleNamespace(limit_per_prompt=limit_per_prompt))
    runner.cache_config = SimpleNamespace(enable_prefix_caching=False)
    runner._get_mm_dummy_batch = record_dummy_batch
    runner.log_warmup_multimodal = lambda *args: None

    with patch.object(hpu_model_runner, "get_pp_group", return_value=SimpleNamespace(is_first_rank=True)), \
            patch("vllm.multimodal.encoder_budget.MultiModalBudget",
                  return_value=SimpleNamespace(mm_limits=mm_limits)), \
            patch.object(hpu_model_runner.bc, "get_pt_compile_only_mode", return_value=False):
        runner.warmup_multimodal_graphs(buckets=[])
    return warmed


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((("image", 1), ("video", 0)), ["image"]),
        ((("image", 0), ("video", 1)), ["video"]),
        ((("image", 1), ("audio", 0)), ["image"]),
        # Reachable with enable_mm_embeds: the encoder never runs.
        ((("image", 0), ("video", 0)), []),
    ],
)
def test_zero_limit_modality_is_not_warmed(counts, expected):
    limit_per_prompt = {modality: SimpleNamespace(count=count) for modality, count in counts}
    warmed = _warmed_modalities(limit_per_prompt, dict(counts))

    assert sorted(set(warmed)) == expected


@pytest.mark.parametrize(("image_count", "expected"), [(0, []), (2, ["vision_chunk"])])
def test_vision_chunk_follows_image_entry_count(image_count, expected):
    # Kimi's 'vision_chunk' keeps its own nonzero limit but takes its count from the generic 'image' entry.
    warmed = _warmed_modalities({"image": SimpleNamespace(count=image_count)}, {"vision_chunk": 999})

    assert sorted(set(warmed)) == expected
