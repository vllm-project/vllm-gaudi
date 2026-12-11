# SPDX-License-Identifier: Apache-2.0
###############################################################################
# Copyright (C) 2026 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################
"""Parsing and limits of VLLM_PROFILE_PROMPT / VLLM_PROFILE_DECODE."""

from types import SimpleNamespace

import pytest

import vllm_gaudi.v1.worker.hpu_model_runner as runner_module
from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


@pytest.fixture
def read_cfg(monkeypatch):
    for name in ('VLLM_PROFILE_PROMPT', 'VLLM_PROFILE_DECODE', 'VLLM_PT_PROFILE'):
        monkeypatch.delenv(name, raising=False)

    def read(developer_mode=True, **env):
        # get_config() is cached, so replace it instead of setting VLLM_DEVELOPER_MODE.
        monkeypatch.setattr(runner_module, 'get_config', lambda: SimpleNamespace(VLLM_DEVELOPER_MODE=developer_mode))
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        runner = HPUModelRunner.__new__(HPUModelRunner)
        runner.model_config = SimpleNamespace(enforce_eager=False)
        return HPUModelRunner._read_profiling_cfg(runner)

    return read


@pytest.mark.parametrize('name, value, expected', [
    ('VLLM_PROFILE_PROMPT', '1,512,0', ((1, 512, 0), None)),
    ('VLLM_PROFILE_DECODE', '8,72', (None, (8, 1, 72))),
    ('VLLM_PT_PROFILE', 'decode_8_72_t', (None, (8, 1, 72))),
])
def test_single_phase(read_cfg, name, value, expected):
    assert read_cfg(**{name: value}) == expected


def test_both_phases_rejected(read_cfg):
    with pytest.raises(AssertionError, match='only one of'):
        read_cfg(VLLM_PROFILE_PROMPT='1,512,0', VLLM_PROFILE_DECODE='8,72')


def test_wrong_arity_rejected(read_cfg):
    with pytest.raises(AssertionError, match='VLLM_PROFILE_DECODE expects'):
        read_cfg(VLLM_PROFILE_DECODE='32,1,400')


@pytest.mark.parametrize('env', [
    (('VLLM_PROFILE_DECODE', '8,72'), ),
    (('VLLM_PT_PROFILE', 'decode_8_72_t'), ),
    (('VLLM_PROFILE_PROMPT', '1,512,0'), ('VLLM_PROFILE_DECODE', '8,72')),
    (('VLLM_PROFILE_DECODE', '32,1,400'), ),
])
def test_ignored_without_developer_mode(read_cfg, env):
    # Not even checked: the server must start as usual.
    assert read_cfg(developer_mode=False, **dict(env)) == (None, None)


def _runner(mode):
    # max_model_len 4096 with block size 128: 32 blocks per request; KV pool of 100 blocks.
    runner = HPUModelRunner.__new__(HPUModelRunner)
    runner.max_model_len = 4096
    runner.block_size = 128
    runner.attn_block_size = 128
    runner.use_contiguous_pa = mode == 'contiguous'
    runner.use_merged_prefill = mode == 'merged'
    runner.bucketing_manager = SimpleNamespace(num_hpu_blocks=100, max_num_prefill_seqs=4)
    return runner


@pytest.mark.parametrize(
    'mode, prompt_cfg, decode_cfg',
    [
        ('', (1, 512, 0), None),
        ('', (1, 512, 28), None),  # 512 + 28 * 128 = 4096
        ('', (1, 4096, 0), None),
        ('merged', (1, 8192, 64), None),  # 4 * ((4096 - 2048) // 128)
        ('', None, (8, 1, 72)),
        ('', None, (8, 1, 200)),  # non-contiguous PA: references may exceed the pool
        ('contiguous', None, (8, 1, 72)),
        ('contiguous', None, (1, 1, 64)),  # contiguous PA: above 1 * 32, within the pool
    ])
def test_shape_within_limits(mode, prompt_cfg, decode_cfg):
    HPUModelRunner._check_profile_shape(_runner(mode), prompt_cfg, decode_cfg)


@pytest.mark.parametrize(
    'mode, prompt_cfg, decode_cfg',
    [
        ('', (1, 4096, 1), None),  # would be cut to fit max_model_len
        ('', (1, 40960, 0), None),
        ('', (0, 512, 0), None),
        ('merged', (1, 8192, 65), None),
        ('', None, (8, 1, 720)),  # more than 8 * 32 blocks
        ('', None, (8, 1, 4)),  # non-contiguous PA needs a block per request
        ('', None, (0, 1, 8)),
        ('contiguous', None, (8, 1, 200)),  # more than the KV pool
    ])
def test_shape_out_of_limits(mode, prompt_cfg, decode_cfg):
    with pytest.raises(ValueError, match='needs'):
        HPUModelRunner._check_profile_shape(_runner(mode), prompt_cfg, decode_cfg)
