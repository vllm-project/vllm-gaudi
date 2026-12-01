# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A seeded request samples the same tokens however the HPU runner schedules it.

Its generator must advance once per token the request keeps. Two rows drew from it besides its own: under async
scheduling the logits row of a prefill chunk that does not finish its prompt, whose sample is thrown away, and the
padded rows of a sampling call, which repeat its first request. The continuation has high entropy, so one extra
draw changes the tokens. Each comparison is between calls of the same shapes, as HPU logits are not guaranteed to be
the same across batch sizes:

- Chunked prompt: async scheduling against sync scheduling, which samples nothing for such a chunk.
- Decode padding: the prompt next to five requests fills a decode bucket of six; next to four it is padded to it.
  The seeded request is submitted first, so it is the first row, the one padding repeats. Prefill sampling calls
  have one logits row per request, so they are not padded.

VLLM_ENABLE_V1_MULTIPROCESSING=0 keeps the schedule deterministic.
"""
import gc
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import pytest  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.getenv("SEEDED_SAMPLING_TEST_MODEL", "Qwen/Qwen3-0.6B")
# Smaller than the long prompt, so it is prefilled in chunks.
MAX_NUM_BATCHED_TOKENS = 512
SEED = 1234

_WORDS = [
    "river", "glass", "orbit", "maple", "violet", "copper", "lantern", "whisper", "canyon", "ember", "harbor",
    "thistle", "quartz", "meadow", "falcon", "velvet"
]


def _long_prompt() -> str:
    x, words = 7, []
    for _ in range(1500):
        x = (x * 1103515245 + 12345) % 2**31
        words.append(_WORDS[x % len(_WORDS)])
    return " ".join(words) + ". Now continue with a strange dream:"


def _seeded(seed: int = SEED) -> SamplingParams:
    return SamplingParams(temperature=1.3, seed=seed, max_tokens=48, ignore_eos=True)


def _run(async_scheduling: bool) -> dict[str, list[int]]:
    llm = LLM(model=MODEL,
              enforce_eager=True,
              async_scheduling=async_scheduling,
              max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
              max_num_seqs=8,
              max_model_len=4096,
              enable_prefix_caching=False,
              gpu_memory_utilization=0.4)
    try:
        prompt = _long_prompt()
        assert len(llm.get_tokenizer()(prompt).input_ids) > 2 * MAX_NUM_BATCHED_TOKENS
        results = {"alone": list(llm.generate([prompt], _seeded())[0].outputs[0].token_ids)}
        others = [f"Write a short story about the number {i}." for i in range(5)]
        unseeded = SamplingParams(temperature=1.3, max_tokens=48, ignore_eos=True)
        for num_others in (5, 4):
            crowd = llm.generate([prompt, *others[:num_others]], [_seeded()] + [unseeded] * num_others)
            results[f"decode_{num_others + 1}"] = list(crowd[0].outputs[0].token_ids)
        if not async_scheduling:
            results["other_seed"] = list(llm.generate([prompt], _seeded(99))[0].outputs[0].token_ids)
        return results
    finally:
        del llm
        gc.collect()


@pytest.fixture(scope="module")
def outputs():
    return {"sync": _run(async_scheduling=False), "async": _run(async_scheduling=True)}


def test_seed_changes_the_output(outputs):
    """Teeth check: with another seed the tokens differ, so an extra draw from the stream shows."""
    assert outputs["sync"]["other_seed"] != outputs["sync"]["alone"]


def test_async_chunked_prefill_keeps_the_seeded_stream(outputs):
    assert outputs["async"]["alone"] == outputs["sync"]["alone"]


@pytest.mark.parametrize("scheduling", ["sync", "async"])
def test_padded_decode_batch_keeps_the_seeded_stream(outputs, scheduling):
    assert outputs[scheduling]["decode_5"] == outputs[scheduling]["decode_6"]
