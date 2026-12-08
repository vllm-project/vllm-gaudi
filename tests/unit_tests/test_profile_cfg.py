# SPDX-License-Identifier: Apache-2.0
###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""Parsing of VLLM_PROFILE_PROMPT / VLLM_PROFILE_DECODE."""

import pytest

from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


@pytest.fixture
def read_cfg(monkeypatch):
    for name in ('VLLM_PROFILE_PROMPT', 'VLLM_PROFILE_DECODE', 'VLLM_PT_PROFILE'):
        monkeypatch.delenv(name, raising=False)

    def read(**env):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return HPUModelRunner._read_profiling_cfg(HPUModelRunner.__new__(HPUModelRunner))

    return read


@pytest.mark.parametrize('name, value, expected', [
    ('VLLM_PROFILE_PROMPT', '1,512,0', ((1, 512, 0), None)),
    ('VLLM_PROFILE_DECODE', '8,72', (None, (8, 1, 72))),
])
def test_single_phase(read_cfg, name, value, expected):
    assert read_cfg(**{name: value}) == expected


def test_both_phases_rejected(read_cfg):
    with pytest.raises(AssertionError, match='only one of'):
        read_cfg(VLLM_PROFILE_PROMPT='1,512,0', VLLM_PROFILE_DECODE='8,72')


def test_wrong_arity_rejected(read_cfg):
    with pytest.raises(AssertionError, match='VLLM_PROFILE_DECODE expects'):
        read_cfg(VLLM_PROFILE_DECODE='32,1,400')
