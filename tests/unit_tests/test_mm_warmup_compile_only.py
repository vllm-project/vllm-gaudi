# SPDX-License-Identifier: Apache-2.0
###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""Multimodal warmup in PT_COMPILE_ONLY_MODE must not leave per-grid vision caches behind.

That mode compiles recipes without executing them, so tensors a vision tower caches during the warmup stay
uninitialized. Qwen2.5-VL caches its rotary tensors per grid; a request at a warmed grid reused them and answered
"!!!!".
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.utils.cache import LRUCache

import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

# The default test image (1770x1180) at max_pixels 262144.
_GRID = (1, 28, 44)


class _VisionTower(torch.nn.Module):
    """Caches per-grid tensors the way Qwen2.5-VL's get_rope_by_thw does."""

    def __init__(self):
        super().__init__()
        self._rope_by_thw_cache = LRUCache(capacity=8)
        self.cached_grids: list[tuple[int, int, int]] = []

    def get_rope_by_thw(self, t, h, w):
        if (t, h, w) not in self._rope_by_thw_cache:
            self._rope_by_thw_cache[(t, h, w)] = torch.empty(t * h * w)
            self.cached_grids.append((t, h, w))
        return self._rope_by_thw_cache[(t, h, w)]


class _Model(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.visual = _VisionTower()
        self.vision_bucket_manager = SimpleNamespace(is_batch_based=False, multimodal_resolutions=[])

    def embed_multimodal(self, **kwargs):
        return [self.visual.get_rope_by_thw(*_GRID)]


def _warm_up(compile_only: bool) -> _Model:
    """Run the real warmup_multimodal_graphs for one explicit image resolution."""
    model = _Model()
    image_limit = SimpleNamespace(count=1, width=1770, height=1180)
    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.model = model
    runner.supports_mm_inputs = True
    runner.vllm_config = MagicMock()
    runner.mm_registry = MagicMock()
    runner.model_config = SimpleNamespace(
        get_multimodal_config=lambda: SimpleNamespace(limit_per_prompt={"image": image_limit}))
    runner._get_mm_dummy_batch = lambda *args, **kwargs: {}
    runner.log_warmup_multimodal = lambda *args: None

    with patch.object(hpu_model_runner, "get_pp_group", return_value=SimpleNamespace(is_first_rank=True)), \
            patch("vllm.multimodal.encoder_budget.MultiModalBudget",
                  return_value=SimpleNamespace(mm_limits={"image": 1})), \
            patch.object(hpu_model_runner.bc, "get_pt_compile_only_mode", return_value=compile_only):
        runner.warmup_multimodal_graphs(buckets=[])
    return model


def test_compile_only_warmup_clears_grid_caches():
    model = _warm_up(compile_only=True)

    assert model.visual.cached_grids == [_GRID]
    assert len(model.visual._rope_by_thw_cache) == 0


def test_executed_warmup_keeps_grid_caches():
    # Outside compile-only mode the warmup really runs, so the cached values are valid.
    model = _warm_up(compile_only=False)

    assert list(model.visual._rope_by_thw_cache.keys()) == [_GRID]
