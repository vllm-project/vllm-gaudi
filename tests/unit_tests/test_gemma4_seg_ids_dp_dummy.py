# SPDX-License-Identifier: Apache-2.0
"""The Gemma4 image segment map must accept the DP dummy prefill row, which has no request."""
from types import SimpleNamespace

import torch

import vllm_gaudi.v1.worker.hpu_model_runner as hpu_model_runner
from vllm_gaudi.v1.worker.hpu_model_runner import DP_DUMMY_PREFILL_REQ_ID, HPUModelRunner


def _runner(monkeypatch):
    monkeypatch.setattr(hpu_model_runner,
                        "async_h2d_copy",
                        lambda src, dest_tensor=None, dtype=None, device=None: torch.as_tensor(src, dtype=dtype))
    image = SimpleNamespace(modality="image", mm_position=SimpleNamespace(offset=2, length=3, is_embed=None))
    real = SimpleNamespace(num_computed_tokens=0, mm_features=[image])
    return SimpleNamespace(requests={"real": real}, device="cpu")


def test_dummy_only_batch_has_no_segments(monkeypatch):
    runner = _runner(monkeypatch)
    assert HPUModelRunner._build_image_seg_ids(runner, [DP_DUMMY_PREFILL_REQ_ID], 1, 8) is None


def test_dummy_row_stays_zero_next_to_a_real_row(monkeypatch):
    runner = _runner(monkeypatch)
    seg = HPUModelRunner._build_image_seg_ids(runner, ["real", DP_DUMMY_PREFILL_REQ_ID], 2, 8)
    assert seg.tolist() == [[0, 0, 1, 1, 1, 0, 0, 0], [0] * 8]
